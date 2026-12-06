"""Shared-weight MLX DecisionEngine and Parallel Gemma4 + Decision coordinator.

Key architectural properties:
1. Zero base-weight duplication: directly references read-only quantized weights of a
   loaded `mlx_lm` or `mlx_vlm` Gemma 4 E2B model (`unsloth/gemma-4-E2B-it-UD-MLX-4bit`)
   and adds SVQ-LoRA deltas functionally without ever mutating base weights.
2. Exact 15-layer KV-prefix state encoding: Gemma 4 E2B shares K/V from layers 0..14
   across layers 15..34 (which also use double-wide 12288 MLPs). Because state tokens
   are never read out and layers 15..34 never produce K/V, encoding the state through
   layers 0..14 only (and stopping right after K/V projection at layer 14) is
   mathematically identical to running all 35 layers while cutting state FLOPs >3x.
3. Memory-safe long-context execution (up to 32K tokens on 16GB Apple Silicon):
   query-chunked SDPA prevents head_dim=512 attention matrix blowup, and token-chunked
   MLP bounds peak intermediate activation memory.
4. Concurrent LLM generation + Decision inference on shared weights: fine-grained
   step-level GPU coordination lets decision calls interleave cleanly between LLM
   decode tokens with zero weight switching and zero weight copying.
"""

from __future__ import annotations

import base64
import concurrent.futures
import io
import itertools
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional, Sequence, TypeVar, Union

import mlx.core as mx
import mlx.nn as nn

from .adapter import SVQLoRAAdapter
from .prompt import encode_question_ids, encode_state_ids
from .schema import DecisionResponse, Request, Usage, build_answer

_T = TypeVar("_T")


class _GPUExecutor:
    """Single-thread priority executor ensuring all MLX GPU ops run on one Metal stream.

    MLX 0.32+ assigns a distinct thread-local default stream per Python thread, so
    cross-thread evaluation of shared lazy graphs/caches can fail with
    `There is no Stream(gpu, N) in current thread`. Running all Metal steps on a
    single dedicated worker thread with a PriorityQueue makes concurrent generation
    and decision calls 100% thread-safe while letting high-priority decision steps
    interleave immediately between LLM decode tokens (~10-20ms wait).
    """

    def __init__(self) -> None:
        self._queue: queue.PriorityQueue[
            tuple[int, int, Optional[Callable[[], Any]], Optional[concurrent.futures.Future]]
        ] = queue.PriorityQueue()
        self._counter = itertools.count()
        self._closed = False
        self._thread = threading.Thread(
            target=self._run, name="gemma-decision-mlx-gpu", daemon=True
        )
        self._thread.start()

    def _run(self) -> None:
        while True:
            _, _, fn, fut = self._queue.get()
            if fn is None:
                break
            try:
                res = fn()
                if fut is not None and not fut.done():
                    fut.set_result(res)
            except BaseException as exc:
                if fut is not None and not fut.done():
                    fut.set_exception(exc)

    def submit(self, fn: Callable[[], _T], *, priority: int = 1) -> _T:
        if threading.current_thread() is self._thread:
            return fn()
        fut: concurrent.futures.Future[_T] = concurrent.futures.Future()
        self._queue.put((priority, next(self._counter), fn, fut))
        return fut.result()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put((999, next(self._counter), None, None))
            self._thread.join(timeout=2.0)


def _chunked_sdpa(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    scale: float,
    mask: Optional[mx.array] = None,
    chunk_q: Optional[int] = None,
) -> mx.array:
    """Memory-safe SDPA that tiles queries when T_q * T_k is large.

    Gemma 4 uses head_dim=256 (sliding) and head_dim=512 (full), where MLX falls back
    from fused FlashAttention to eager Q @ K^T. Adaptive query tiling caps peak
    attention scratch memory to ~300-550 MB even at 32,768 tokens while maximizing
    GPU utilization and producing mathematically identical outputs.
    """
    t_q = q.shape[2]
    t_k = k.shape[2]
    if mask is not None or (t_q * t_k <= 2048 * 2048):
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=mask)
    if chunk_q is None:
        # Target ~8M attention elements per head per chunk (~128-256 MB total for 8 heads in bf16)
        chunk_q = max(256, min(1024, (16_000_000 // max(t_k, 1) // 256) * 256 or 256))
    if t_q <= chunk_q:
        return mx.fast.scaled_dot_product_attention(q, k, v, scale=scale, mask=None)
    chunks = []
    for start in range(0, t_q, chunk_q):
        end = min(start + chunk_q, t_q)
        out_c = mx.fast.scaled_dot_product_attention(
            q[:, :, start:end, :], k, v, scale=scale, mask=None
        )
        mx.eval(out_c)
        chunks.append(out_c)
    return mx.concatenate(chunks, axis=2)


def _get_text_model(base_model: nn.Module) -> nn.Module:
    """Extract the underlying Gemma4TextModel from mlx_lm or mlx_vlm Gemma4 models."""
    if hasattr(base_model, "language_model") and hasattr(
        base_model.language_model, "model"
    ):
        return base_model.language_model.model
    if hasattr(base_model, "model") and hasattr(base_model.model, "layers"):
        return base_model.model
    if hasattr(base_model, "layers"):
        return base_model
    raise TypeError(f"Unsupported Gemma4 model container: {type(base_model)}")


def _compute_per_layer_inputs(
    g4: nn.Module,
    x_ids: Optional[mx.array],
    h_scaled: mx.array,
    input_embeddings: mx.array,
    raw_per_layer_inputs: Optional[mx.array],
    num_layers: int,
) -> list[Optional[mx.array]]:
    """Compute per-layer input tensors for both mlx_lm and mlx_vlm Gemma4TextModel."""
    if not getattr(g4, "hidden_size_per_layer_input", 0):
        return [None] * num_layers

    if raw_per_layer_inputs is None:
        if hasattr(g4, "_get_per_layer_inputs"):
            raw_per_layer_inputs = g4._get_per_layer_inputs(x_ids, input_embeddings)
        else:
            raw_per_layer_inputs = g4.get_per_layer_inputs(x_ids)

    if hasattr(g4, "_project_per_layer_inputs"):
        pli = g4._project_per_layer_inputs(h_scaled, raw_per_layer_inputs)
    else:
        pli = g4.project_per_layer_inputs(h_scaled, raw_per_layer_inputs)

    return [pli[:, :, i, :] for i in range(num_layers)]


def _compute_previous_kvs(g4: nn.Module) -> list[int]:
    if hasattr(g4, "previous_kvs"):
        return list(g4.previous_kvs)
    num_layers = len(g4.layers)
    num_shared = getattr(g4.config, "num_kv_shared_layers", 0)
    prev = list(range(num_layers))
    if num_shared > 0:
        m = num_layers - num_shared
        kvs_by_type: dict[str, int] = {}
        for i in range(m):
            kvs_by_type[g4.layers[i].layer_type] = i
        for j in range(m, num_layers):
            prev[j] = kvs_by_type[g4.layers[j].layer_type]
    return prev


@dataclass
class EncodedState:
    """Cached 15-layer bidirectional KV prefix for a decision state."""

    kvs: list[tuple[mx.array, mx.array]]
    length: int


class DecisionEngine:
    """Strands Decider v2 compatible engine sharing a base Gemma 4 MLX model."""

    def __init__(
        self,
        base_model: nn.Module,
        tokenizer: Any,
        adapter: SVQLoRAAdapter,
        *,
        processor: Optional[Any] = None,
        model_name: str = "unsloth/gemma-4-E2B-it-UD-MLX-4bit+svq-lora",
        max_length: int = 32768,
        sdpa_chunk_q: Optional[int] = None,
        mlp_chunk_tokens: int = 2048,
        gpu_executor: Optional[_GPUExecutor] = None,
    ):
        self.base_model = base_model
        self.g4 = _get_text_model(base_model)
        self.tokenizer = tokenizer
        self.processor = processor
        self.adapter = adapter
        self.model_name = model_name
        self.max_length = max_length
        self.sdpa_chunk_q = sdpa_chunk_q
        self.mlp_chunk_tokens = mlp_chunk_tokens
        self._executor = gpu_executor

        self._num_layers = len(self.g4.layers)
        self._num_kv_shared = getattr(self.g4.config, "num_kv_shared_layers", 0)
        self._first_kv_shared = self._num_layers - self._num_kv_shared
        self._previous_kvs = _compute_previous_kvs(self.g4)

    def _mlp_with_adapter(
        self, layer: nn.Module, hn: mx.array, prefix: str
    ) -> mx.array:
        """Apply MLP + SVQ-LoRA, chunking along sequence length for very long states."""
        seq_len = hn.shape[1]
        if seq_len <= self.mlp_chunk_tokens:
            gate = self.adapter.apply(layer.mlp.gate_proj, hn, f"{prefix}.mlp.gate_proj")
            up = self.adapter.apply(layer.mlp.up_proj, hn, f"{prefix}.mlp.up_proj")
            return self.adapter.apply(
                layer.mlp.down_proj, nn.gelu_approx(gate) * up, f"{prefix}.mlp.down_proj"
            )
        chunks = []
        for start in range(0, seq_len, self.mlp_chunk_tokens):
            end = min(start + self.mlp_chunk_tokens, seq_len)
            sub = hn[:, start:end, :]
            gate = self.adapter.apply(layer.mlp.gate_proj, sub, f"{prefix}.mlp.gate_proj")
            up = self.adapter.apply(layer.mlp.up_proj, sub, f"{prefix}.mlp.up_proj")
            out_c = self.adapter.apply(
                layer.mlp.down_proj, nn.gelu_approx(gate) * up, f"{prefix}.mlp.down_proj"
            )
            mx.eval(out_c)
            chunks.append(out_c)
        return mx.concatenate(chunks, axis=1)

    def encode_state_ids(
        self,
        state_ids: Sequence[int],
        *,
        inputs_embeds: Optional[mx.array] = None,
        raw_per_layer_inputs: Optional[mx.array] = None,
    ) -> EncodedState:
        """Phase 1: Encode state prefix bidirectionally through layers 0..14 only."""
        g4 = self.g4
        adapter = self.adapter

        if inputs_embeds is None:
            x_ids = mx.array([list(state_ids)], dtype=mx.int32)
            emb = g4.embed_tokens(x_ids)
            h = emb * g4.embed_scale
        else:
            x_ids = mx.array([list(state_ids)], dtype=mx.int32)
            emb = inputs_embeds
            h = inputs_embeds

        per_layer_inputs = _compute_per_layer_inputs(
            g4, x_ids, h, emb, raw_per_layer_inputs, self._first_kv_shared
        )

        state_kvs: list[tuple[mx.array, mx.array]] = []
        for layer_idx in range(self._first_kv_shared):
            layer = g4.layers[layer_idx]
            pli = per_layer_inputs[layer_idx]
            prefix = f"layers.{layer_idx}"

            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            B, T, _ = hn.shape

            k = adapter.apply(
                attn.k_proj, hn, f"{prefix}.self_attn.k_proj"
            ).reshape(B, T, attn.n_kv_heads, attn.head_dim)
            v = adapter.apply(
                attn.v_proj, hn, f"{prefix}.self_attn.v_proj"
            ).reshape(B, T, attn.n_kv_heads, attn.head_dim)
            keys = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=0)
            values = attn.v_norm(v).transpose(0, 2, 1, 3)
            state_kvs.append((keys, values))

            # Last KV-producing layer: no subsequent layer reads state hidden states!
            if layer_idx == self._first_kv_shared - 1:
                break

            q = adapter.apply(
                attn.q_proj, hn, f"{prefix}.self_attn.q_proj"
            ).reshape(B, T, attn.n_heads, attn.head_dim)
            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=0)

            out = _chunked_sdpa(
                q, keys, values, scale=attn.scale, mask=None, chunk_q=self.sdpa_chunk_q
            )
            out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
            out = adapter.apply(attn.o_proj, out, f"{prefix}.self_attn.o_proj")
            h = residual + layer.post_attention_layernorm(out)

            residual = h
            hn = layer.pre_feedforward_layernorm(h)
            mlp_out = self._mlp_with_adapter(layer, hn, prefix)
            h = residual + layer.post_feedforward_layernorm(mlp_out)

            if layer.per_layer_input_gate is not None and pli is not None:
                residual = h
                g = adapter.apply(
                    layer.per_layer_input_gate, h, f"{prefix}.per_layer_input_gate"
                )
                g = nn.gelu_approx(g) * pli
                g = adapter.apply(
                    layer.per_layer_projection, g, f"{prefix}.per_layer_projection"
                )
                g = layer.post_per_layer_input_norm(g)
                h = residual + g

            if layer.layer_scalar is not None:
                h = h * layer.layer_scalar

            if T > 1024:
                mx.eval(h, keys, values)

        mx.eval(state_kvs)
        return EncodedState(kvs=state_kvs, length=len(state_ids))

    def score_question_ids(
        self,
        encoded_state: EncodedState,
        question_ids: Sequence[int],
        codes: Sequence[str],
    ) -> list[float]:
        """Phase 2: Score one question against the cached bidirectional state prefix."""
        g4 = self.g4
        adapter = self.adapter
        x_ids = mx.array([list(question_ids)], dtype=mx.int32)
        emb = g4.embed_tokens(x_ids)
        h = emb * g4.embed_scale

        per_layer_inputs = _compute_per_layer_inputs(
            g4, x_ids, h, emb, None, self._num_layers
        )

        intermediates: list[Optional[tuple[mx.array, mx.array]]] = [
            None
        ] * self._num_layers
        state_len = encoded_state.length

        for layer_idx in range(self._num_layers):
            layer = g4.layers[layer_idx]
            pli = per_layer_inputs[layer_idx]
            prefix = f"layers.{layer_idx}"

            residual = h
            hn = layer.input_layernorm(h)
            attn = layer.self_attn
            B, T, _ = hn.shape

            q = adapter.apply(
                attn.q_proj, hn, f"{prefix}.self_attn.q_proj"
            ).reshape(B, T, attn.n_heads, attn.head_dim)
            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=state_len)

            if layer_idx < self._first_kv_shared:
                k_q = adapter.apply(
                    attn.k_proj, hn, f"{prefix}.self_attn.k_proj"
                ).reshape(B, T, attn.n_kv_heads, attn.head_dim)
                v_q = adapter.apply(
                    attn.v_proj, hn, f"{prefix}.self_attn.v_proj"
                ).reshape(B, T, attn.n_kv_heads, attn.head_dim)
                k_q = attn.rope(
                    attn.k_norm(k_q).transpose(0, 2, 1, 3), offset=state_len
                )
                v_q = attn.v_norm(v_q).transpose(0, 2, 1, 3)
                k_s, v_s = encoded_state.kvs[layer_idx]
                keys = mx.concatenate([k_s, k_q], axis=2)
                values = mx.concatenate([v_s, v_q], axis=2)
                intermediates[layer_idx] = (keys, values)
            else:
                prev = intermediates[self._previous_kvs[layer_idx]]
                assert prev is not None
                keys, values = prev

            out = _chunked_sdpa(
                q, keys, values, scale=attn.scale, mask=None, chunk_q=self.sdpa_chunk_q
            )
            out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
            out = adapter.apply(attn.o_proj, out, f"{prefix}.self_attn.o_proj")
            h = residual + layer.post_attention_layernorm(out)

            residual = h
            hn = layer.pre_feedforward_layernorm(h)
            mlp_out = self._mlp_with_adapter(layer, hn, prefix)
            h = residual + layer.post_feedforward_layernorm(mlp_out)

            if layer.per_layer_input_gate is not None and pli is not None:
                residual = h
                g = adapter.apply(
                    layer.per_layer_input_gate, h, f"{prefix}.per_layer_input_gate"
                )
                g = nn.gelu_approx(g) * pli
                g = adapter.apply(
                    layer.per_layer_projection, g, f"{prefix}.per_layer_projection"
                )
                g = layer.post_per_layer_input_norm(g)
                h = residual + g

            if layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        # Pool at last token of question
        h_last = g4.norm(h[:, -1:, :])[0, 0, :].astype(mx.float32)
        code_indices = mx.array([adapter.code_to_idx[c] for c in codes], dtype=mx.int32)
        sub_readout = adapter.readout_weight[code_indices].astype(mx.float32)
        logits = h_last @ sub_readout.T
        if adapter.final_logit_softcapping is not None:
            cap = float(adapter.final_logit_softcapping)
            logits = mx.tanh(logits / cap) * cap
        probs = mx.softmax(logits / adapter.temperature, axis=-1)
        mx.eval(probs)
        return [float(p) for p in probs.tolist()]

    def _prepare_multimodal_state(
        self, request: Request
    ) -> tuple[list[int], Optional[mx.array], Optional[mx.array]]:
        """Encode optional images using shared mlx_vlm vision tower if available."""
        if not request.images:
            return encode_state_ids(self.tokenizer, request.state), None, None

        if not hasattr(self.base_model, "get_input_embeddings") or self.processor is None:
            raise RuntimeError(
                "Image inputs require a multimodal base model loaded with mlx_vlm "
                "and its processor passed to DecisionEngine(..., processor=processor)."
            )

        from PIL import Image

        pil_images = []
        for img_item in request.images:
            if isinstance(img_item, str):
                b64 = img_item.split(",", 1)[1] if "," in img_item else img_item
                pil_images.append(Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB"))
            else:
                pil_images.append(img_item)

        ip = getattr(self.processor, "image_processor", self.processor)
        proc_out = ip(pil_images)
        if isinstance(proc_out, tuple):
            image_data, num_soft_tokens = proc_out
        else:
            image_data, num_soft_tokens = proc_out, None

        pixel_values = mx.array(image_data["pixel_values"])
        image_position_ids = (
            mx.array(image_data["image_position_ids"])
            if "image_position_ids" in image_data
            else None
        )

        image_features = self.base_model.encode_image(pixel_values, image_position_ids)
        mx.eval(image_features)
        if num_soft_tokens is not None:
            counts = [int(n) for n in num_soft_tokens]
        elif image_features.ndim == 3:
            counts = [int(image_features.shape[1])] * int(image_features.shape[0])
        else:
            per_img = int(image_features.shape[0]) // len(pil_images)
            counts = [per_img] * len(pil_images)

        state_ids = encode_state_ids(
            self.tokenizer, request.state, image_token_counts=counts
        )
        x_ids = mx.array([state_ids], dtype=mx.int32)
        emb_feats = self.base_model.get_input_embeddings(
            input_ids=x_ids,
            pixel_values=pixel_values,
            image_position_ids=image_position_ids,
            cached_image_features=image_features,
        )
        return state_ids, emb_feats.inputs_embeds, emb_feats.per_layer_inputs

    def evaluate(
        self,
        request: Union[Request, dict[str, Any]],
    ) -> DecisionResponse:
        """Evaluate a Strands Request (1 state + N questions) and return calibrated answers."""
        t0 = time.perf_counter()
        req = (
            request
            if isinstance(request, Request)
            else Request.model_validate(request)
        )

        # Pre-tokenize all questions outside the GPU lock
        encoded_questions: list[tuple[str, Any, list[int], list[str]]] = []
        for qname, qspec in req.questions.items():
            q_ids, codes = encode_question_ids(
                self.tokenizer, qspec, codes=self.adapter.codes
            )
            encoded_questions.append((qname, qspec, q_ids, codes))

        # Encode state once on the shared GPU executor (priority=0 preempts decode steps)
        def _run_step(fn):
            if self._executor is not None:
                return self._executor.submit(fn, priority=0)
            return fn()

        def _encode_phase():
            state_ids, inputs_embeds, raw_pli = self._prepare_multimodal_state(req)
            for qname, _, q_ids, _ in encoded_questions:
                if len(state_ids) + len(q_ids) > self.max_length:
                    raise ValueError(
                        f"Prompt for question {qname!r} has {len(state_ids) + len(q_ids)} "
                        f"tokens, exceeding max_length={self.max_length}"
                    )
            es = self.encode_state_ids(
                state_ids,
                inputs_embeds=inputs_embeds,
                raw_per_layer_inputs=raw_pli,
            )
            return state_ids, es

        state_ids, encoded_state = _run_step(_encode_phase)

        # Score each question against the shared state prefix.
        answers = {}
        total_q_tokens = 0
        for qname, qspec, q_ids, codes in encoded_questions:
            total_q_tokens += len(q_ids)
            probs = _run_step(
                lambda q_ids=q_ids, codes=codes: self.score_question_ids(
                    encoded_state, q_ids, codes
                )
            )
            answers[qname] = build_answer(qspec, probs)

        latency_ms = (time.perf_counter() - t0) * 1000.0
        return DecisionResponse(
            model=self.model_name,
            answers=answers,
            usage=Usage(
                state_tokens=len(state_ids),
                question_tokens=total_q_tokens,
                total_tokens=len(state_ids) + total_q_tokens,
            ),
            latency_ms=latency_ms,
        )


class SharedGemma4Engine:
    """Runs Gemma 4 E2B-it generation and Strands Decision inference concurrently on ONE base model.

    Both workloads share 100% of the ~4.0 GB quantized Gemma 4 weights in unified memory.
    A fine-grained step-level GPU lock coordinates Metal command submission so:
    - Decision queries can run in parallel with streaming LLM generation (interleaving
      between decode tokens with ~10-20ms wait),
    - Neither workload mutates base weights or interferes with the other's KV cache.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: Any,
        adapter: SVQLoRAAdapter,
        *,
        processor: Optional[Any] = None,
        model_name: str = "unsloth/gemma-4-E2B-it-UD-MLX-4bit",
        max_decision_length: int = 32768,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.processor = processor
        self.adapter = adapter
        # Ensure all lazy non-parameter buffers (e.g. ProportionalRoPE._freqs) are
        # materialized on the creator thread before submitting work to _GPUExecutor.
        g4 = _get_text_model(model)
        lazy_bufs = []
        for layer in g4.layers:
            rope = getattr(layer.self_attn, "rope", None)
            if rope is not None:
                for attr in ("_freqs", "freqs"):
                    buf = getattr(rope, attr, None)
                    if isinstance(buf, mx.array):
                        lazy_bufs.append(buf)
        if lazy_bufs:
            mx.eval(*lazy_bufs)
        self._executor = _GPUExecutor()
        self.decision = DecisionEngine(
            base_model=model,
            tokenizer=tokenizer,
            adapter=adapter,
            processor=processor,
            model_name=f"{model_name}+svq-lora",
            max_length=max_decision_length,
            gpu_executor=self._executor,
        )

    def close(self) -> None:
        self._executor.close()

    @classmethod
    def from_pretrained(
        cls,
        base_model_path: str,
        adapter_path: str,
        *,
        adapter_subfolder: Optional[str] = None,
        base_revision: Optional[str] = None,
        adapter_revision: Optional[str] = None,
        multimodal: bool = False,
        max_decision_length: int = 32768,
    ) -> "SharedGemma4Engine":
        """Load the base Unsloth MLX model once and attach the SVQ-LoRA decision adapter.

        Both `base_model_path` and `adapter_path` accept either a local directory or a
        Hugging Face Hub repo ID. When loading from a multi-preset HF adapter repo, pass
        `adapter_subfolder="compact" | "balanced" | "high"`.
        """
        from .extract import resolve_hf_snapshot

        display_name = base_model_path
        resolved_base = base_model_path
        try:
            resolved_base = str(
                resolve_hf_snapshot(base_model_path, revision=base_revision)
            )
        except FileNotFoundError:
            # Let mlx_lm / mlx_vlm download from Hugging Face Hub directly
            resolved_base = base_model_path

        if multimodal:
            import mlx_vlm

            load_kwargs = {"revision": base_revision} if base_revision and resolved_base == base_model_path else {}
            model, processor = mlx_vlm.load(resolved_base, **load_kwargs)
            tokenizer = getattr(processor, "tokenizer", processor)
        else:
            import mlx_lm

            load_kwargs = {"revision": base_revision} if base_revision and resolved_base == base_model_path else {}
            model, tokenizer = mlx_lm.load(resolved_base, **load_kwargs)
            processor = None

        mx.eval(model.parameters())
        adapter = SVQLoRAAdapter.load(
            adapter_path,
            subfolder=adapter_subfolder,
            revision=adapter_revision,
        )
        return cls(
            model=model,
            tokenizer=tokenizer,
            adapter=adapter,
            processor=processor,
            model_name=display_name,
            max_decision_length=max_decision_length,
        )

    def decide(self, request: Union[Request, dict[str, Any]]) -> DecisionResponse:
        """Run a calibrated decision query (safe to call concurrently with generate)."""
        return self.decision.evaluate(request)

    def stream_generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        apply_chat_template: bool = False,
        prefill_step_size: int = 512,
    ) -> Iterator[str]:
        """Stream tokens from the untouched Gemma 4 E2B-it base model, yielding the GPU lock every step.

        Uses an explicit single-stream synchronous-step loop (instead of mlx_lm's internal
        thread-bound async generation_stream) so concurrent decision() calls from any Python
        thread interleave safely between decode tokens with zero stream conflicts.
        """
        from mlx_lm.sample_utils import make_sampler

        if apply_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            text = self.tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            prompt_ids = self.tokenizer.encode(text)
        else:
            prompt_ids = self.tokenizer.encode(prompt)

        sampler = make_sampler(temp=temperature, top_p=top_p)
        eos_ids = set(getattr(self.tokenizer, "eos_token_ids", None) or [])
        if hasattr(self.tokenizer, "eos_token_id") and self.tokenizer.eos_token_id is not None:
            eos_ids.add(self.tokenizer.eos_token_id)

        detokenizer = self.tokenizer.detokenizer
        detokenizer.reset()

        cache = self._executor.submit(lambda: self.model.make_cache(), priority=1)

        # Prefill in chunks so concurrent decision calls never wait long even on long prompts
        pos = 0
        total_len = len(prompt_ids)
        while pos + prefill_step_size < total_len:
            chunk_ids = prompt_ids[pos : pos + prefill_step_size]

            def _prefill_step(ids=chunk_ids):
                c = mx.array([ids], dtype=mx.int32)
                _ = self.model(c, cache=cache)
                mx.eval([kv.state for kv in cache])

            self._executor.submit(_prefill_step, priority=1)
            pos += prefill_step_size

        # Final prefill chunk -> first generated token
        last_ids = prompt_ids[pos:]

        def _first_step():
            last_chunk = mx.array([last_ids], dtype=mx.int32)
            logits = self.model(last_chunk, cache=cache)[:, -1, :]
            logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            y = sampler(logprobs)
            mx.eval(y)
            return int(y.item())

        token = self._executor.submit(_first_step, priority=1)

        for _ in range(max_tokens):
            if token in eos_ids:
                break
            detokenizer.add_token(token)
            segment = detokenizer.last_segment
            if segment:
                yield segment

            def _decode_step(tok=token):
                logits = self.model(mx.array([[tok]], dtype=mx.int32), cache=cache)[:, -1, :]
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                y = sampler(logprobs)
                mx.eval(y)
                return int(y.item())

            token = self._executor.submit(_decode_step, priority=1)

        detokenizer.finalize()
        if detokenizer.last_segment:
            yield detokenizer.last_segment

    def generate(
        self,
        prompt: str,
        *,
        max_tokens: int = 256,
        temperature: float = 0.0,
        top_p: float = 1.0,
        apply_chat_template: bool = False,
    ) -> str:
        """Generate text from the shared Gemma 4 E2B-it base model."""
        return "".join(
            self.stream_generate(
                prompt,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                apply_chat_template=apply_chat_template,
            )
        )
