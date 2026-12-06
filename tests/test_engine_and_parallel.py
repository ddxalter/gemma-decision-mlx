"""End-to-end MLX integration tests: accuracy, invariance, zero weight mutation, and parallel execution."""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pytest


def _find_cached_snapshot(repo_id: str) -> Optional[Path]:
    hub = (
        Path(os.environ["HF_HUB_CACHE"]).expanduser()
        if os.environ.get("HF_HUB_CACHE")
        else (
            Path(os.environ["HF_HOME"]).expanduser() / "hub"
            if os.environ.get("HF_HOME")
            else Path.home() / ".cache/huggingface/hub"
        )
    )
    snaps = sorted((hub / f"models--{repo_id.replace('/', '--')}" / "snapshots").glob("*"))
    return snaps[-1] if snaps else None


def _resolve_default_adapter_dir() -> Path:
    if os.environ.get("GEMMA_DECISION_ADAPTER_DIR"):
        return Path(os.environ["GEMMA_DECISION_ADAPTER_DIR"]).expanduser()
    root = Path(__file__).resolve().parent.parent
    for cand in (root / "adapters" / "balanced", root / "hf_release" / "balanced"):
        if (cand / "adapter_config.json").is_file():
            return cand
    return root / "adapters" / "balanced"


ADAPTER_DIR = _resolve_default_adapter_dir()
STRANDS_SNAP = _find_cached_snapshot("StrandsAgents/strands-decider-E2B-gemma4-v2-2611")
UNSLOTH_SNAP = _find_cached_snapshot("unsloth/gemma-4-E2B-it-UD-MLX-4bit")
STRANDS_DIRS = [str(STRANDS_SNAP)] if STRANDS_SNAP else []
UNSLOTH_DIRS = [str(UNSLOTH_SNAP)] if UNSLOTH_SNAP else []


def _has_metal() -> bool:
    try:
        import mlx.core as mx

        return mx.metal.is_available()
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not (_has_metal() and ADAPTER_DIR.exists() and STRANDS_DIRS and UNSLOTH_DIRS),
    reason="Requires Apple Silicon Metal GPU, local models, and extracted adapters/balanced",
)


@pytest.fixture(scope="module")
def shared_engine():
    from gemma_decision_mlx.engine import SharedGemma4Engine

    return SharedGemma4Engine.from_pretrained(UNSLOTH_DIRS[0], str(ADAPTER_DIR))


def test_adapter_memory_budget(shared_engine):
    mb = shared_engine.adapter.memory_bytes() / 1e6
    # balanced preset (r=64 SVQ-int4) should be ~59.7 MB (< 65 MB)
    assert 50.0 <= mb <= 65.0, f"Unexpected adapter size: {mb:.2f} MB"
    assert len(shared_engine.adapter.modules) == 275


def test_zero_base_weight_mutation(shared_engine):
    import mlx.core as mx

    x = mx.array([[2, 105, 2364, 107, 9259, 106, 107, 105, 4368, 107]], dtype=mx.int32)
    logits_before = shared_engine.model(x)[:, -1, :64]
    mx.eval(logits_before)
    before_np = np.array(logits_before.astype(mx.float32))

    # Run a decision query using the same base model
    resp = shared_engine.decide(
        {
            "state": "Help! My payouts have been failing for 3 days!",
            "questions": {
                "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
            },
        }
    )
    assert resp.answers["urgent"].noul > 0.8

    logits_after = shared_engine.model(x)[:, -1, :64]
    mx.eval(logits_after)
    after_np = np.array(logits_after.astype(mx.float32))
    assert np.array_equal(before_np, after_np), "Base Gemma 4 weights or outputs were altered!"


def test_question_independence_and_order_invariance(shared_engine):
    state = "The desk lamp I got is the wrong size, can I swap it!! This is unacceptable."
    q_route = {
        "type": "choice",
        "instructions": "Which team should handle this message?",
        "criteria": {"returns": None, "fraud": None, "shipping": None},
    }
    q_urgent = {"type": "noul", "instructions": "Does the customer need an answer today?"}
    q_frust = {
        "type": "score",
        "instructions": "How frustrated is the customer?",
        "criteria": ["calm", "annoyed", "angry", "furious"],
    }

    r1 = shared_engine.decide({"state": state, "questions": {"route": q_route}})
    r2 = shared_engine.decide(
        {"state": state, "questions": {"frust": q_frust, "urgent": q_urgent, "route": q_route}}
    )
    for opt in q_route["criteria"]:
        p1 = r1.answers["route"].probabilities[opt]
        p2 = r2.answers["route"].probabilities[opt]
        assert abs(p1 - p2) < 1e-4, f"Question leakage detected for {opt}: {p1} vs {p2}"


def test_prefix_15layer_equivalence_with_full_35layer(shared_engine):
    """Verify our 15-layer KV-prefix shortcut matches running all 35 layers on state+question."""
    import mlx.core as mx
    import mlx.nn as nn

    with open(f"{STRANDS_DIRS[0]}/golden_vectors.jsonl") as f:
        row = json.loads(f.readline())

    s_ids = row["state_ids"]
    qd = row["questions"]["route"]
    q_ids = qd["question_ids"]
    codes = qd["codes"]

    # Fast 15-layer prefix-cached path
    es = shared_engine.decision.encode_state_ids(s_ids)
    probs_fast = np.array(shared_engine.decision.score_question_ids(es, q_ids, codes))

    # Naive full 35-layer single-pass path with explicit prefix_bidir mask
    g4 = shared_engine.decision.g4
    adapter = shared_engine.adapter
    ids = s_ids + q_ids
    S, L = len(s_ids), len(ids)
    x_ids = mx.array([ids], dtype=mx.int32)
    emb = g4.embed_tokens(x_ids)
    h = emb * g4.embed_scale
    pli = g4._project_per_layer_inputs(h, g4._get_per_layer_inputs(x_ids, emb))
    plis = [pli[:, :, i, :] for i in range(len(g4.layers))]

    idx = np.arange(L)
    allowed = (idx[None, :] < S) | (idx[:, None] >= S)
    mask = mx.array(allowed[None, None, :, :])

    intermediates = [None] * len(g4.layers)
    first_kv = len(g4.layers) - g4.config.num_kv_shared_layers
    for i, layer in enumerate(g4.layers):
        prefix = f"layers.{i}"
        res = h
        hn = layer.input_layernorm(h)
        attn = layer.self_attn
        B, T, _ = hn.shape
        q = adapter.apply(attn.q_proj, hn, f"{prefix}.self_attn.q_proj").reshape(B, T, attn.n_heads, attn.head_dim)
        q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=0)
        if i < first_kv:
            k = adapter.apply(attn.k_proj, hn, f"{prefix}.self_attn.k_proj").reshape(B, T, attn.n_kv_heads, attn.head_dim)
            v = adapter.apply(attn.v_proj, hn, f"{prefix}.self_attn.v_proj").reshape(B, T, attn.n_kv_heads, attn.head_dim)
            keys = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=0)
            values = attn.v_norm(v).transpose(0, 2, 1, 3)
            intermediates[i] = (keys, values)
        else:
            keys, values = intermediates[g4.previous_kvs[i]]
        out = mx.fast.scaled_dot_product_attention(q, keys, values, scale=attn.scale, mask=mask)
        out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
        out = adapter.apply(attn.o_proj, out, f"{prefix}.self_attn.o_proj")
        h = res + layer.post_attention_layernorm(out)

        res = h
        hn = layer.pre_feedforward_layernorm(h)
        gate = adapter.apply(layer.mlp.gate_proj, hn, f"{prefix}.mlp.gate_proj")
        up = adapter.apply(layer.mlp.up_proj, hn, f"{prefix}.mlp.up_proj")
        h = res + layer.post_feedforward_layernorm(
            adapter.apply(layer.mlp.down_proj, nn.gelu_approx(gate) * up, f"{prefix}.mlp.down_proj")
        )
        res = h
        g = nn.gelu_approx(adapter.apply(layer.per_layer_input_gate, h, f"{prefix}.per_layer_input_gate")) * plis[i]
        h = res + layer.post_per_layer_input_norm(adapter.apply(layer.per_layer_projection, g, f"{prefix}.per_layer_projection"))
        h = h * layer.layer_scalar

    h_last = g4.norm(h[:, -1:, :])[0, 0, :].astype(mx.float32)
    c_idx = mx.array([adapter.code_to_idx[c] for c in codes], dtype=mx.int32)
    logits = h_last @ adapter.readout_weight[c_idx].astype(mx.float32).T
    logits = mx.tanh(logits / 30.0) * 30.0
    probs_full = np.array(mx.softmax(logits / adapter.temperature, axis=-1).tolist())

    max_diff = float(np.max(np.abs(probs_fast - probs_full)))
    # bf16 GEMM tiling over length S+Q vs S and Q introduces ~0.005-0.01 probability jitter across 35 layers
    assert max_diff < 1e-2, f"15-layer prefix shortcut diverged from 35-layer full pass: max_diff={max_diff}"
    assert int(np.argmax(probs_fast)) == int(np.argmax(probs_full))


def test_parallel_generation_and_decision(shared_engine):
    """Run streaming Gemma 4 E2B-it generation concurrently with Decision queries on shared weights."""
    import mlx.core as mx

    mx.reset_peak_memory()
    t0 = time.perf_counter()
    gen_events: list[tuple[float, str]] = []
    dec_events: list[tuple[float, object]] = []
    errors: list[Exception] = []

    def worker_gen():
        try:
            for chunk in shared_engine.stream_generate(
                "List three benefits of quantized weight sharing on Apple Silicon in 3 brief bullets.",
                max_tokens=64,
                temperature=0.0,
                apply_chat_template=True,
            ):
                gen_events.append((time.perf_counter() - t0, chunk))
        except Exception as e:
            errors.append(e)

    def worker_dec():
        try:
            for msg in [
                "Help! My payouts have been failing for 3 days!",
                "The app crashes every time I open the home page!! This is unacceptable.",
            ]:
                resp = shared_engine.decide(
                    {
                        "state": msg,
                        "questions": {
                            "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
                            "team": {
                                "type": "choice",
                                "instructions": "Which team should handle this?",
                                "criteria": {"billing": None, "technical": None, "sales": None},
                            },
                        },
                    }
                )
                dec_events.append((time.perf_counter() - t0, resp))
        except Exception as e:
            errors.append(e)

    tg = threading.Thread(target=worker_gen)
    td = threading.Thread(target=worker_dec)
    tg.start()
    time.sleep(0.05)
    td.start()
    tg.join()
    td.join()

    assert not errors, f"Parallel execution raised errors: {errors}"
    full_text = "".join(c for _, c in gen_events).strip()
    assert len(full_text) > 20
    assert len(dec_events) == 2
    assert dec_events[0][1].answers["team"].choice == "billing"
    assert dec_events[0][1].answers["urgent"].noul > 0.7
    assert dec_events[1][1].answers["team"].choice == "technical"
    assert dec_events[1][1].answers["urgent"].noul > 0.7

    # Verify peak memory stayed well under 5.5 GB on 16 GB unified memory!
    peak_mb = mx.get_peak_memory() / 1e6
    assert peak_mb < 5500.0, f"Peak memory too high: {peak_mb:.1f} MB"
