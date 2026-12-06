"""CLI for gemma-decision-mlx: extract, ask, eval, serve, and demo-parallel."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Optional

import typer

from .schema import Request

PRESET_NAMES = ("compact", "balanced", "high", "pure-svd-r64")

app = typer.Typer(
    name="gemma-decision-mlx",
    help="Shared-weight MLX Decision Model interface & SVQ-LoRA adapter for Gemma 4 E2B.",
)

DEFAULT_BASE_MLX = "unsloth/gemma-4-E2B-it-UD-MLX-4bit"
DEFAULT_BASE_BF16 = "google/gemma-4-E2B-it"
DEFAULT_STRANDS = "StrandsAgents/strands-decider-E2B-gemma4-v2-2611"


@app.command()
def extract(
    output_dir: Path = typer.Argument(..., help="Directory to write adapter.safetensors & adapter_config.json"),
    preset: str = typer.Option("balanced", help=f"Preset: {', '.join(PRESET_NAMES)}"),
    method: Optional[str] = typer.Option(None, help="Extraction method override: qsvd or svd"),
    base_model: str = typer.Option(DEFAULT_BASE_BF16, help="Base bf16 Gemma 4 model path or HF repo ID"),
    strands_model: str = typer.Option(DEFAULT_STRANDS, help="Strands Decider v2 path or HF repo ID"),
    target_mlx_model: str = typer.Option(DEFAULT_BASE_MLX, help="Target Unsloth MLX model for QSVD compensation"),
    mlp_rank: Optional[int] = typer.Option(None, help="Override rank for MLP projections"),
    other_rank: Optional[int] = typer.Option(None, help="Override rank for attention & per-layer projections"),
    bits: Optional[int] = typer.Option(-1, help="Override quantization bits (3, 4, 8, or 0 for bf16)"),
    group_size: Optional[int] = typer.Option(None, help="Override MLX affine quantization group size"),
    calib_samples: int = typer.Option(64, help="Number of generic calibration prompts for QSVD"),
    temperature: Optional[float] = typer.Option(None, help="Override calibration temperature"),
):
    """Extract a compact SVQ-LoRA / QSVD decision adapter from base + Strands checkpoints."""
    from .extract import PRESETS, extract_svq_lora_adapter

    if preset not in PRESETS:
        raise typer.BadParameter(f"Unknown preset {preset!r}. Choose from {list(PRESETS.keys())}")
    q_bits = None if bits == 0 else bits
    typer.echo(f"Extracting preset={preset!r} -> {output_dir}")

    def _progress(i: int, total: int, key: str):
        if i % 50 == 0 or i == total:
            typer.echo(f"  [{i}/{total}] {key}")

    adapter = extract_svq_lora_adapter(
        base_model_dir=base_model,
        strands_model_dir=strands_model,
        output_dir=output_dir,
        target_mlx_model=target_mlx_model,
        preset=preset,
        method=method,
        mlp_rank=mlp_rank,
        other_rank=other_rank,
        bits=q_bits,
        group_size=group_size,
        calib_samples=calib_samples,
        temperature=temperature,
        progress_cb=_progress,
    )
    summary = adapter.summary()
    typer.echo(f"Done! Adapter saved to {output_dir} ({summary['total_mb']:.2f} MB, {summary['num_modules']} modules)")


@app.command()
def ask(
    adapter_dir: str = typer.Argument(..., help="Local adapter directory or Hugging Face repo ID"),
    state: str = typer.Option(..., "--state", help="State text (or JSON object/list)"),
    noul: list[str] = typer.Option([], "--noul", help="Yes/no question"),
    choice: list[str] = typer.Option([], "--choice", help="Choice question as 'Question?=opt1,opt2,opt3'"),
    score: list[str] = typer.Option([], "--score", help="Score question as 'Question?=low,mid,high'"),
    base_model: str = typer.Option(DEFAULT_BASE_MLX, help="Unsloth MLX base model path or HF repo ID"),
    subfolder: Optional[str] = typer.Option(None, help="Adapter subfolder (e.g. compact, balanced, high)"),
    revision: Optional[str] = typer.Option(None, help="Optional HF revision for adapter repo"),
    as_json: bool = typer.Option(False, "--json", help="Print full JSON response"),
):
    """Evaluate one or more decision questions on a state."""
    from .engine import SharedGemma4Engine

    questions = {}
    for idx, q in enumerate(noul):
        questions[f"noul_{idx}"] = {"type": "noul", "instructions": q}
    for idx, spec in enumerate(choice):
        inst, opts_str = spec.split("=", 1)
        opts = [o.strip() for o in opts_str.split(",") if o.strip()]
        questions[f"choice_{idx}"] = {
            "type": "choice",
            "instructions": inst.strip(),
            "criteria": {o: None for o in opts},
        }
    for idx, spec in enumerate(score):
        inst, lvls_str = spec.split("=", 1)
        lvls = [o.strip() for o in lvls_str.split(",") if o.strip()]
        questions[f"score_{idx}"] = {
            "type": "score",
            "instructions": inst.strip(),
            "criteria": lvls,
        }
    if not questions:
        raise typer.BadParameter("Provide at least one --noul, --choice, or --score question.")

    parsed_state = state
    if state.startswith(("{", "[")):
        try:
            parsed_state = json.loads(state)
        except json.JSONDecodeError:
            pass

    engine = SharedGemma4Engine.from_pretrained(
        base_model,
        adapter_dir,
        adapter_subfolder=subfolder,
        adapter_revision=revision,
    )
    resp = engine.decide(Request.model_validate({"state": parsed_state, "questions": questions}))

    if as_json:
        typer.echo(resp.model_dump_json(indent=2))
        return

    for qname, ans in resp.answers.items():
        if ans.type == "noul":
            typer.echo(f"{qname} noul = {ans.noul:.3f}")
        elif ans.type == "choice":
            typer.echo(f"{qname} -> {ans.choice} (confidence {ans.confidence:.3f})")
            for opt, p in ans.probabilities.items():
                typer.echo(f"    {opt:24s} {p:.3f}")
        elif ans.type == "score":
            typer.echo(f"{qname} score = {ans.score:.2f} (confidence {ans.confidence:.3f})")
            for idx, (lbl, p) in enumerate(zip(ans.legend, ans.probabilities, strict=True)):
                typer.echo(f"    {idx}: {lbl:36s} {p:.3f}")
    typer.echo(f"\n[{resp.usage.state_tokens} state + {resp.usage.question_tokens} q tokens | {resp.latency_ms:.1f} ms]")


@app.command("eval")
def evaluate_golden(
    adapter_dir: str = typer.Argument(..., help="Local adapter directory or Hugging Face repo ID"),
    base_model: str = typer.Option(DEFAULT_BASE_MLX, help="Unsloth MLX base model path or HF repo ID"),
    subfolder: Optional[str] = typer.Option(None, help="Adapter subfolder (e.g. compact, balanced, high)"),
    revision: Optional[str] = typer.Option(None, help="Optional HF revision for adapter repo"),
    strands_model: str = typer.Option(DEFAULT_STRANDS, help="Strands Decider v2 path containing golden_vectors.jsonl"),
    max_state_len: int = typer.Option(32768, help="Max state token length to evaluate"),
    limit: Optional[int] = typer.Option(None, help="Optional max number of rows"),
):
    """Evaluate an adapter against Strands golden_vectors.jsonl."""
    import mlx.core as mx
    import numpy as np

    from .engine import SharedGemma4Engine
    from .extract import resolve_hf_snapshot

    strands_snap = resolve_hf_snapshot(strands_model)
    engine = SharedGemma4Engine.from_pretrained(
        base_model,
        adapter_dir,
        adapter_subfolder=subfolder,
        adapter_revision=revision,
    )

    with open(strands_snap / "golden_vectors.jsonl") as f:
        rows = [
            json.loads(line)
            for line in f
            if not json.loads(line).get("images")
            and len(json.loads(line)["state_ids"]) <= max_state_len
        ]
    if limit is not None:
        rows = rows[:limit]

    kls, tvds, max_diffs, argmax_ok, total_q = [], [], [], 0, 0
    t0 = time.perf_counter()
    for i, r in enumerate(rows, 1):
        es = engine.decision.encode_state_ids(r["state_ids"])
        for _qn, qd in r["questions"].items():
            probs = np.array(engine.decision.score_question_ids(es, qd["question_ids"], qd["codes"]))
            ref = np.array(qd["probabilities"])
            kls.append(float(np.sum(ref * np.log((ref + 1e-12) / (probs + 1e-12)))))
            tvds.append(0.5 * float(np.sum(np.abs(probs - ref))))
            max_diffs.append(float(np.max(np.abs(probs - ref))))
            argmax_ok += int(np.argmax(probs) == np.argmax(ref))
            total_q += 1
        if i % 50 == 0 or i == len(rows):
            typer.echo(f"  [{i}/{len(rows)}] argmax={argmax_ok}/{total_q} ({100*argmax_ok/total_q:.2f}%) mean_KL={np.mean(kls):.5f}")

    dt = time.perf_counter() - t0
    typer.echo("\n=== Golden Vector Evaluation Summary ===")
    typer.echo(f"Adapter:       {adapter_dir} ({engine.adapter.memory_bytes()/1e6:.2f} MB)")
    typer.echo(f"Rows/Questions:{len(rows)} / {total_q}")
    typer.echo(f"Argmax match:  {argmax_ok}/{total_q} ({100*argmax_ok/total_q:.2f}%)")
    typer.echo(f"Mean KL:       {np.mean(kls):.5f}  (Median: {np.median(kls):.5f}, P95: {np.percentile(kls, 95):.5f})")
    typer.echo(f"Mean TVD:      {np.mean(tvds):.4f}  (Mean max |dp|: {np.mean(max_diffs):.4f})")
    typer.echo(f"Throughput:    {1000*dt/len(rows):.1f} ms/request")
    typer.echo(f"MLX Memory:    active={mx.get_active_memory()/1e6:.1f} MB | peak={mx.get_peak_memory()/1e6:.1f} MB")


@app.command("demo-parallel")
def demo_parallel(
    adapter_dir: str = typer.Argument(..., help="Local adapter directory or Hugging Face repo ID"),
    base_model: str = typer.Option(DEFAULT_BASE_MLX, help="Unsloth MLX base model path or HF repo ID"),
    subfolder: Optional[str] = typer.Option(None, help="Adapter subfolder (e.g. compact, balanced, high)"),
    revision: Optional[str] = typer.Option(None, help="Optional HF revision for adapter repo"),
):
    """Run Gemma 4 E2B-it text generation and Decision queries concurrently on shared weights."""
    import mlx.core as mx

    from .engine import SharedGemma4Engine

    engine = SharedGemma4Engine.from_pretrained(
        base_model,
        adapter_dir,
        adapter_subfolder=subfolder,
        adapter_revision=revision,
    )
    base_mem = mx.get_active_memory() / 1e6
    typer.echo(
        f"Loaded shared model + adapter ({engine.adapter.memory_bytes()/1e6:.1f} MB adapter) "
        f"| active={base_mem:.1f} MB"
    )

    gen_tokens = []
    decision_results = []
    t_start = time.perf_counter()

    def run_gen():
        for chunk in engine.stream_generate(
            "Explain in 3 short sentences how weight sharing saves memory in multi-task AI inference.",
            max_tokens=96,
            temperature=0.0,
            apply_chat_template=True,
        ):
            gen_tokens.append((time.perf_counter() - t_start, chunk))

    def run_decisions():
        reqs = [
            {
                "state": "Help! My payouts have been failing for 3 days!",
                "questions": {
                    "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
                    "team": {
                        "type": "choice",
                        "instructions": "Which team should handle this?",
                        "criteria": {"billing": None, "sales": None, "retail": None},
                    },
                },
            },
            {
                "state": "Hi, just wondering if you offer an annual discount on the starter plan.",
                "questions": {
                    "urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
                    "team": {
                        "type": "choice",
                        "instructions": "Which team should handle this?",
                        "criteria": {"billing": None, "sales": None, "retail": None},
                    },
                },
            },
        ]
        for r in reqs:
            t0 = time.perf_counter()
            resp = engine.decide(r)
            decision_results.append((time.perf_counter() - t_start, (time.perf_counter() - t0) * 1000.0, resp))

    th_gen = threading.Thread(target=run_gen)
    th_dec = threading.Thread(target=run_decisions)
    th_gen.start()
    time.sleep(0.05)  # start decisions mid-generation!
    th_dec.start()
    th_gen.join()
    th_dec.join()

    typer.echo("\n=== Parallel Execution Results ===")
    typer.echo(f"Total wall time: {(time.perf_counter() - t_start)*1000:.1f} ms")
    typer.echo(f"Peak MLX memory: {mx.get_peak_memory()/1e6:.1f} MB (active: {mx.get_active_memory()/1e6:.1f} MB)")
    typer.echo(f"\nGenerated text ({len(gen_tokens)} chunks, first={gen_tokens[0][0]*1000:.0f}ms, last={gen_tokens[-1][0]*1000:.0f}ms):")
    typer.echo("  " + "".join(c for _, c in gen_tokens).strip())
    typer.echo("\nDecisions completed mid-stream:")
    for ts, lat, resp in decision_results:
        typer.echo(
            f"  @t={ts*1000:.0f}ms ({lat:.1f}ms): "
            f"urgent={resp.answers['urgent'].noul:.3f}, "
            f"team={resp.answers['team'].choice} ({resp.answers['team'].confidence:.3f})"
        )


@app.command()
def serve(
    adapter_dir: str = typer.Argument(..., help="Local adapter directory or Hugging Face repo ID"),
    base_model: str = typer.Option(DEFAULT_BASE_MLX, help="Unsloth MLX base model path or HF repo ID"),
    subfolder: Optional[str] = typer.Option(None, help="Adapter subfolder (e.g. compact, balanced, high)"),
    revision: Optional[str] = typer.Option(None, help="Optional HF revision for adapter repo"),
    host: str = typer.Option("127.0.0.1", help="Bind host"),
    port: int = typer.Option(8000, help="Bind port"),
    multimodal: bool = typer.Option(False, help="Load with mlx_vlm for image decision support"),
):
    """Serve Strands-compatible /v1/systemone and shared /v1/generate over HTTP."""
    import uvicorn
    from fastapi import FastAPI
    from pydantic import BaseModel

    from .engine import SharedGemma4Engine

    engine = SharedGemma4Engine.from_pretrained(
        base_model,
        adapter_dir,
        adapter_subfolder=subfolder,
        adapter_revision=revision,
        multimodal=multimodal,
    )

    api = FastAPI(title="gemma-decision-mlx")

    class GenerateBody(BaseModel):
        prompt: str
        max_tokens: int = 256
        temperature: float = 0.0
        apply_chat_template: bool = True

    @api.get("/health")
    @api.get("/ping")
    def health():
        return {"status": "ok", "adapter": engine.adapter.summary()}

    @api.post("/v1/systemone")
    def systemone(req: Request):
        return engine.decide(req).model_dump(exclude_none=True)

    @api.post("/v1/generate")
    def generate(body: GenerateBody):
        text = engine.generate(
            body.prompt,
            max_tokens=body.max_tokens,
            temperature=body.temperature,
            apply_chat_template=body.apply_chat_template,
        )
        return {"text": text}

    uvicorn.run(api, host=host, port=port)


if __name__ == "__main__":
    app()
