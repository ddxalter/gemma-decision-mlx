"""Memory-safe streaming extractor: converts Strands Decider v2 + Base Gemma 4 -> SVQ-LoRA adapter.

Supports two extraction methods:
1. `qsvd` (default, recommended): Full-Covariance Quantization-Compensated SVD.
   Computes W_strands - dequant(W_q) against the target Unsloth MLX quantized model,
   weighted by damped input activation covariance C_x^(alpha/2) collected on generic
   calibration prompts (disjoint from golden vectors). Simultaneously embeds the Strands
   decision fine-tune AND repairs Unsloth's 4-bit MLP quantization error in one compact
   SVQ-LoRA adapter — achieving ~39% lower KL divergence than even 629 MB lossless bf16
   pure-delta LoRA at only 59.7–118.6 MB!
2. `svd`: Pure streaming delta SVD on W_strands - W_base (requires no calibration pass).

Streams one tensor at a time from the 9.5 GB bf16 safetensors checkpoints so peak RAM
stays well within a 16 GB Apple Silicon machine.
"""

from __future__ import annotations

import glob
import importlib.metadata as importlib_metadata
import json
import os
import platform
import struct
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Literal, Optional, Sequence, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from .adapter import SVQLoRAAdapter, SVQLoRAModule, quantize_factor
from .prompt import BOS_TOKEN_ID, _encode_no_special


@dataclass(frozen=True)
class ExtractionPreset:
    name: str
    mlp_rank: int
    other_rank: int
    bits: Optional[int]  # 3, 4, 8, or None (bf16)
    group_size: int
    method: Literal["qsvd", "svd"]
    alpha: float
    damp: float
    description: str


PRESETS: dict[str, ExtractionPreset] = {
    "compact": ExtractionPreset(
        name="compact",
        mlp_rank=32,
        other_rank=32,
        bits=4,
        group_size=32,
        method="qsvd",
        alpha=0.50,
        damp=0.05,
        description="~33.5 MB QSVD SVQ-int4 (r=32): ultra-low memory (~0.8% of base)",
    ),
    "balanced": ExtractionPreset(
        name="balanced",
        mlp_rank=64,
        other_rank=64,
        bits=4,
        group_size=64,
        method="qsvd",
        alpha=0.50,
        damp=0.05,
        description="~59.7 MB QSVD SVQ-int4 (r=64): best accuracy-per-MB (~1.4% of base, ~98.8% argmax)",
    ),
    "high": ExtractionPreset(
        name="high",
        mlp_rank=128,
        other_rank=128,
        bits=4,
        group_size=64,
        method="qsvd",
        alpha=0.50,
        damp=0.05,
        description="~118.6 MB QSVD SVQ-int4 (r=128): highest fidelity (~2.8% of base, ~99.2% argmax)",
    ),
    "pure-svd-r64": ExtractionPreset(
        name="pure-svd-r64",
        mlp_rank=64,
        other_rank=64,
        bits=4,
        group_size=64,
        method="svd",
        alpha=0.0,
        damp=0.05,
        description="~59.7 MB pure delta SVQ-int4 (r=64): fast calibration-free extraction",
    ),
}

# Built-in diverse fallback prompts (completely disjoint from Strands golden_vectors)
# used only if no local calibration dataset (e.g. dolly-15k) is cached.
_BUILTIN_CALIB_STATES: tuple[tuple[str, str], ...] = (
    (
        "The quarterly deployment finished at 02:15 UTC with zero downtime across all three regions. Latency p99 dropped from 42ms to 29ms after enabling connection pooling.",
        "Did the deployment complete without service interruption?",
    ),
    (
        "Order #88412 was marked delivered on Tuesday, but the recipient reported the parcel never arrived at the lobby desk. Carrier GPS logs show a drop-off two streets away.",
        "Which operational category best fits this incident?",
    ),
    (
        "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]",
        "Does this function preserve ascending sort order for duplicate values?",
    ),
    (
        '{"service": "auth-gateway", "status": "degraded", "error_rate": 0.14, "region": "ap-northeast-1", "recent_change": "jwt-key-rotation"}',
        "Should this alert page the on-call engineer immediately?",
    ),
    (
        "Photosynthesis converts light energy into chemical energy stored in glucose molecules, releasing oxygen as a byproduct of splitting water in photosystem II.",
        "Is the scientific summary factually accurate?",
    ),
    (
        "Thank you for sending the revised contract draft. Our legal team reviewed sections 4 and 7 and requests clarifying the data retention period before signing next week.",
        "What is the sender's tone and readiness to close?",
    ),
    (
        "Warning: disk usage on /var/lib/postgres reached 94% on primary node db-01. WAL archiving is lagging by 18 minutes due to S3 throttling.",
        "Rate the severity of this infrastructure warning.",
    ),
    (
        "The patient reported mild seasonal allergies with no fever, shortness of breath, or chest discomfort. Over-the-counter antihistamines relieved symptoms within two days.",
        "Does this case indicate an emergency triage escalation?",
    ),
)

_ADAPTED_SUBPATHS: tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
    "per_layer_input_gate",
    "per_layer_projection",
)


class StreamingSafeTensorReader:
    """Zero-copy-header, single-tensor streaming reader for bf16/f32 safetensors."""

    def __init__(self, path: Union[str, Path]):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        header_len = struct.unpack("<Q", self._f.read(8))[0]
        self.header = json.loads(self._f.read(header_len))
        self._data_offset = 8 + header_len

    def keys(self) -> list[str]:
        return [k for k in self.header.keys() if k != "__metadata__"]

    def read_raw(self, key: str) -> bytes:
        meta = self.header[key]
        start, end = meta["data_offsets"]
        self._f.seek(self._data_offset + start)
        return self._f.read(end - start)

    def read_f32(self, key: str) -> np.ndarray:
        meta = self.header[key]
        dtype = meta["dtype"]
        shape = meta["shape"]
        raw = self.read_raw(key)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)
        if dtype == "F32":
            return np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
        if dtype == "F16":
            return np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
        raise ValueError(f"Unsupported dtype {dtype} for tensor {key}")

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "StreamingSafeTensorReader":
        return self

    def __exit__(self, *args) -> None:
        self.close()


def _hf_hub_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache/huggingface/hub"


def resolve_hf_snapshot(
    repo_or_path: str,
    *,
    repo_type: Literal["model", "dataset"] = "model",
    revision: Optional[str] = None,
) -> Path:
    """Resolve either a local directory path or a locally cached Hugging Face repo snapshot."""
    p = Path(repo_or_path).expanduser()
    if p.exists():
        return p
    prefix = "datasets" if repo_type == "dataset" else "models"
    repo_dir = _hf_hub_cache_dir() / f"{prefix}--{repo_or_path.replace('/', '--')}"
    if revision:
        rev_dir = repo_dir / "snapshots" / revision
        if rev_dir.exists():
            return rev_dir
    ref_main = repo_dir / "refs" / "main"
    if ref_main.is_file():
        ref_sha = ref_main.read_text().strip()
        cand = repo_dir / "snapshots" / ref_sha
        if cand.exists():
            return cand
    matches = sorted(glob.glob(str(repo_dir / "snapshots/*")))
    if matches:
        return Path(matches[-1])
    raise FileNotFoundError(
        f"Could not find local path or cached HF snapshot for {repo_or_path!r}"
    )


def _snapshot_revision(path: Path) -> Optional[str]:
    if path.parent.name == "snapshots" and len(path.name) >= 7:
        return path.name
    return None


def _collect_software_versions() -> dict[str, str]:
    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
    }
    for pkg in ("mlx", "mlx-lm", "mlx-vlm", "numpy", "safetensors", "transformers", "huggingface-hub"):
        try:
            versions[pkg] = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            pass
    return versions


def fast_exact_top_svd(
    dw_mx: mx.array, rank: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact top-r SVD using MLX GPU Gram matrix + float64 symmetric eigendecomposition."""
    m, n = dw_mx.shape
    r = min(rank, m, n)
    if m >= n:
        gram = np.array(dw_mx.T @ dw_mx, dtype=np.float64)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:r]
        s = np.sqrt(np.maximum(evals[order], 0.0)).astype(np.float32)
        v = evecs[:, order].astype(np.float32)  # (n, r)
        u = np.array(dw_mx @ mx.array(v, dtype=mx.float32), dtype=np.float32)
        nz = s > 1e-12
        u[:, nz] /= s[None, nz]
        vt = v.T  # (r, n)
    else:
        gram = np.array(dw_mx @ dw_mx.T, dtype=np.float64)
        evals, evecs = np.linalg.eigh(gram)
        order = np.argsort(evals)[::-1][:r]
        s = np.sqrt(np.maximum(evals[order], 0.0)).astype(np.float32)
        u = evecs[:, order].astype(np.float32)  # (m, r)
        vt = np.array(mx.array(u.T, dtype=mx.float32) @ dw_mx, dtype=np.float32)
        nz = s > 1e-12
        vt[nz, :] /= s[nz, None]
    return u, s, vt


def _load_calibration_prompts(
    tokenizer,
    n_samples: int = 64,
    custom_prompts: Optional[Sequence[str]] = None,
) -> tuple[list[list[int]], dict[str, Optional[str]]]:
    """Build generic strands-chat calibration token sequences (disjoint from golden vectors)."""
    texts: list[str] = []
    calib_meta: dict[str, Optional[str]] = {"source": "builtin", "revision": None}
    if custom_prompts:
        texts.extend(custom_prompts)
        calib_meta["source"] = "custom"
    else:
        dolly_files = sorted(
            glob.glob(
                str(
                    _hf_hub_cache_dir()
                    / "datasets--databricks--databricks-dolly-15k/snapshots/*/*.jsonl"
                )
            )
        )
        if dolly_files:
            dolly_path = Path(dolly_files[-1])
            calib_meta = {
                "source": "databricks/databricks-dolly-15k",
                "revision": _snapshot_revision(dolly_path.parent),
            }
            with open(dolly_path) as f:
                for line in f:
                    row = json.loads(line)
                    body = f"{row.get('context') or row.get('instruction', '')}\n{row.get('response', '')}".strip()
                    inst = row.get("instruction", "Classify this text.")
                    texts.append(
                        f"<|turn>user\n<state>\n{body}\n</state>\n"
                        f'<question type="choice">\nSelect exactly one option.\n{inst}\n'
                        f"<options>\nA. yes\nB. no\nC. maybe\n</options>\n"
                        f"Answer with the code of one option.\n</question><turn|>\n<|turn>model\n"
                    )
                    if len(texts) >= n_samples * 3:
                        break
        else:
            for body, inst in _BUILTIN_CALIB_STATES:
                texts.append(
                    f"<|turn>user\n<state>\n{body}\n</state>\n"
                    f'<question type="choice">\nSelect exactly one option.\n{inst}\n'
                    f"<options>\nA. low\nB. medium\nC. high\n</options>\n"
                    f"Answer with the code of one option.\n</question><turn|>\n<|turn>model\n"
                )

    prompts: list[list[int]] = []
    for txt in texts:
        ids = [BOS_TOKEN_ID] + _encode_no_special(tokenizer, txt)
        if 24 <= len(ids) <= 384:
            prompts.append(ids)
        if len(prompts) >= n_samples:
            break
    return prompts, calib_meta


def _collect_activation_covariance(
    mlx_model: nn.Module,
    tokenizer,
    bootstrap_adapter: Optional[SVQLoRAAdapter],
    n_samples: int = 64,
    custom_prompts: Optional[Sequence[str]] = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Optional[str]]]:
    """Collect GPU-accumulated input RMS and full covariance C_x across all 35 layers."""
    prompts, calib_meta = _load_calibration_prompts(
        tokenizer, n_samples=n_samples, custom_prompts=custom_prompts
    )
    g4 = mlx_model.language_model.model
    first_kv_shared = g4.config.num_hidden_layers - g4.config.num_kv_shared_layers

    sq_sums: dict[str, mx.array] = {}
    cov_sums: dict[str, mx.array] = {}
    counts: dict[str, int] = {}

    def acc_diag(key: str, x: mx.array):
        x2 = mx.sum(x.astype(mx.float32) ** 2, axis=(0, 1))
        sq_sums[key] = x2 if key not in sq_sums else (sq_sums[key] + x2)
        counts[key] = counts.get(key, 0) + int(x.shape[1])

    def acc_cov(key: str, x: mx.array):
        xf = x[0].astype(mx.float32)
        c = xf.T @ xf
        cov_sums[key] = c if key not in cov_sums else (cov_sums[key] + c)

    def apply_lin(lin, x, key):
        if bootstrap_adapter is not None:
            return bootstrap_adapter.apply(lin, x, key)
        return lin(x)

    for ids in prompts:
        x_ids = mx.array([ids], dtype=mx.int32)
        emb = g4.embed_tokens(x_ids)
        h = emb * g4.embed_scale
        pli = g4._project_per_layer_inputs(h, g4._get_per_layer_inputs(x_ids, emb))
        per_layer_inputs = [pli[:, :, i, :] for i in range(len(g4.layers))]
        intermediates = [None] * len(g4.layers)

        for layer_idx, (layer, prev_idx, pli_i) in enumerate(
            zip(g4.layers, g4.previous_kvs, per_layer_inputs, strict=True)
        ):
            prefix = f"layers.{layer_idx}"
            residual = h
            hn = layer.input_layernorm(h)
            acc_diag(f"{prefix}.attn_in", hn)
            acc_cov(f"{prefix}.attn_in", hn)

            attn = layer.self_attn
            B, T, _ = hn.shape
            q = apply_lin(attn.q_proj, hn, f"{prefix}.self_attn.q_proj").reshape(
                B, T, attn.n_heads, attn.head_dim
            )
            q = attn.rope(attn.q_norm(q).transpose(0, 2, 1, 3), offset=0)

            if layer_idx < first_kv_shared:
                k = apply_lin(attn.k_proj, hn, f"{prefix}.self_attn.k_proj").reshape(
                    B, T, attn.n_kv_heads, attn.head_dim
                )
                v = apply_lin(attn.v_proj, hn, f"{prefix}.self_attn.v_proj").reshape(
                    B, T, attn.n_kv_heads, attn.head_dim
                )
                keys = attn.rope(attn.k_norm(k).transpose(0, 2, 1, 3), offset=0)
                values = attn.v_norm(v).transpose(0, 2, 1, 3)
                intermediates[layer_idx] = (keys, values)
            else:
                keys, values = intermediates[prev_idx]

            out = mx.fast.scaled_dot_product_attention(
                q, keys, values, scale=attn.scale, mask=None
            )
            out = out.transpose(0, 2, 1, 3).reshape(B, T, -1)
            acc_diag(f"{prefix}.self_attn.o_proj", out)
            out = apply_lin(attn.o_proj, out, f"{prefix}.self_attn.o_proj")
            h = residual + layer.post_attention_layernorm(out)

            residual = h
            hn = layer.pre_feedforward_layernorm(h)
            acc_diag(f"{prefix}.mlp_in", hn)
            acc_cov(f"{prefix}.mlp_in", hn)
            gate = apply_lin(layer.mlp.gate_proj, hn, f"{prefix}.mlp.gate_proj")
            up = apply_lin(layer.mlp.up_proj, hn, f"{prefix}.mlp.up_proj")
            act = nn.gelu_approx(gate) * up
            acc_diag(f"{prefix}.mlp.down_proj", act)
            mlp_out = apply_lin(layer.mlp.down_proj, act, f"{prefix}.mlp.down_proj")
            h = residual + layer.post_feedforward_layernorm(mlp_out)

            if layer.per_layer_input_gate is not None:
                residual = h
                acc_diag(f"{prefix}.per_layer_input_gate", h)
                acc_cov(f"{prefix}.per_layer_input_gate", h)
                g = apply_lin(
                    layer.per_layer_input_gate, h, f"{prefix}.per_layer_input_gate"
                )
                g = nn.gelu_approx(g) * pli_i
                acc_diag(f"{prefix}.per_layer_projection", g)
                acc_cov(f"{prefix}.per_layer_projection", g)
                g = apply_lin(
                    layer.per_layer_projection, g, f"{prefix}.per_layer_projection"
                )
                h = residual + layer.post_per_layer_input_norm(g)
            if layer.layer_scalar is not None:
                h = h * layer.layer_scalar

        mx.eval(list(sq_sums.values()), list(cov_sums.values()))

    rms = {
        k: np.sqrt(np.array(sq_sums[k], dtype=np.float64) / counts[k] + 1e-8).astype(
            np.float32
        )
        for k in sq_sums
    }
    cov = {
        k: (np.array(cov_sums[k], dtype=np.float64) / counts[k]) for k in cov_sums
    }
    return rms, cov, calib_meta


def _dequantize_mlx_linear(g4: nn.Module, layer_idx: int, subpath: str) -> np.ndarray:
    obj = g4.layers[layer_idx]
    for p in subpath.split("."):
        obj = getattr(obj, p)
    if hasattr(obj, "scales"):
        w = mx.dequantize(
            obj.weight, obj.scales, obj.biases, group_size=obj.group_size, bits=obj.bits
        )
        return np.array(w.astype(mx.float32), dtype=np.float32)
    return np.array(obj.weight.astype(mx.float32), dtype=np.float32)


def extract_svq_lora_adapter(
    base_model_dir: str,
    strands_model_dir: str,
    output_dir: Union[str, Path],
    *,
    target_mlx_model: str = "unsloth/gemma-4-E2B-it-UD-MLX-4bit",
    preset: str = "balanced",
    method: Optional[Literal["qsvd", "svd"]] = None,
    mlp_rank: Optional[int] = None,
    other_rank: Optional[int] = None,
    bits: Optional[int] = -1,
    group_size: Optional[int] = None,
    alpha: Optional[float] = None,
    damp: Optional[float] = None,
    calib_samples: int = 64,
    temperature: Optional[float] = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> SVQLoRAAdapter:
    """Extract a compact SVQ-LoRA (or full-covariance QSVD) decision adapter."""
    p = PRESETS[preset]
    ext_method = method if method is not None else p.method
    r_mlp = mlp_rank if mlp_rank is not None else p.mlp_rank
    r_other = other_rank if other_rank is not None else p.other_rank
    q_bits = p.bits if bits == -1 else bits
    gs = group_size if group_size is not None else p.group_size
    ext_alpha = alpha if alpha is not None else p.alpha
    ext_damp = damp if damp is not None else p.damp

    base_snap = resolve_hf_snapshot(base_model_dir)
    strands_snap = resolve_hf_snapshot(strands_model_dir)

    with open(strands_snap / "decision_config.json") as f:
        dcfg = json.load(f)
    readout_w = mx.load(str(strands_snap / "readout.safetensors"))["weight"]

    t0 = time.perf_counter()
    modules: dict[str, SVQLoRAModule] = {}
    ranks_used: dict[str, int] = {}
    target_snap: Optional[Path] = None
    calib_meta: dict[str, Optional[str]] = {"source": None, "revision": None}

    if ext_method == "svd":
        with (
            StreamingSafeTensorReader(base_snap / "model.safetensors") as r_base,
            StreamingSafeTensorReader(strands_snap / "model.safetensors") as r_strands,
        ):
            changed_keys = [
                k
                for k in sorted(r_base.keys())
                if r_base.read_raw(k) != r_strands.read_raw(k)
            ]
            total = len(changed_keys)
            for idx, k in enumerate(changed_keys, start=1):
                short_k = k.removeprefix("model.language_model.").removesuffix(".weight")
                r_target = r_mlp if ".mlp." in short_k else r_other
                if r_target <= 0:
                    continue
                dw = r_strands.read_f32(k) - r_base.read_f32(k)
                u, s, vt = fast_exact_top_svd(mx.array(dw, dtype=mx.float32), rank=r_target)
                modules[short_k] = SVQLoRAModule(
                    vt=quantize_factor(mx.array(vt), bits=q_bits, group_size=gs),
                    u=quantize_factor(mx.array(u), bits=q_bits, group_size=gs),
                    s=mx.array(s).astype(mx.bfloat16),
                )
                ranks_used[short_k] = int(len(s))
                if progress_cb is not None:
                    progress_cb(idx, total, short_k)
    elif ext_method == "qsvd":
        import mlx_lm

        target_snap = resolve_hf_snapshot(target_mlx_model)
        mlx_model, tokenizer = mlx_lm.load(str(target_snap))
        mx.eval(mlx_model.parameters())
        g4 = mlx_model.language_model.model
        first_kv_shared = g4.config.num_hidden_layers - g4.config.num_kv_shared_layers

        # Step 1: Quick bootstrap r=32 pure-delta adapter to collect realistic decider activations
        boot_mods: dict[str, SVQLoRAModule] = {}
        with (
            StreamingSafeTensorReader(base_snap / "model.safetensors") as r_base,
            StreamingSafeTensorReader(strands_snap / "model.safetensors") as r_strands,
        ):
            for layer_idx in range(len(g4.layers)):
                prefix = f"layers.{layer_idx}"
                for sp in _ADAPTED_SUBPATHS:
                    if layer_idx >= first_kv_shared and sp in (
                        "self_attn.k_proj",
                        "self_attn.v_proj",
                    ):
                        continue
                    bk = f"{prefix}.{sp}"
                    st_k = f"model.language_model.{bk}.weight"
                    dw = r_strands.read_f32(st_k) - r_base.read_f32(st_k)
                    u, s, vt = fast_exact_top_svd(mx.array(dw, dtype=mx.float32), rank=32)
                    boot_mods[bk] = SVQLoRAModule(
                        vt=quantize_factor(mx.array(vt), bits=4, group_size=32),
                        u=quantize_factor(mx.array(u), bits=4, group_size=32),
                        s=mx.array(s).astype(mx.bfloat16),
                    )
        boot_adapter = SVQLoRAAdapter(boot_mods, readout_w, dcfg)
        boot_adapter.eval()

        # Step 2: Collect activation RMS + full covariance C_x on generic prompts
        rms, cov, calib_meta = _collect_activation_covariance(
            mlx_model, tokenizer, boot_adapter, n_samples=calib_samples
        )
        del boot_adapter, boot_mods
        mx.clear_cache()

        # Precompute symmetric matrix powers C^(alpha/2) and C^(-alpha/2)
        cov_powers: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ck, cmat in cov.items():
            d = cmat.shape[0]
            tr_mean = float(np.trace(cmat)) / d + 1e-12
            c_reg = cmat / tr_mean + ext_damp * np.eye(d, dtype=np.float64)
            evals, evecs = np.linalg.eigh(c_reg)
            evals = np.maximum(evals, ext_damp * 0.5)
            p_pos = (evals ** (0.5 * ext_alpha)).astype(np.float32)
            p_neg = (evals ** (-0.5 * ext_alpha)).astype(np.float32)
            qf = evecs.astype(np.float32)
            cov_powers[ck] = (
                (qf * p_pos[None, :]) @ qf.T,
                (qf * p_neg[None, :]) @ qf.T,
            )

        # Step 3: Closed-form Covariance-Weighted QSVD on (W_strands - dequant(W_q))
        tasks = [
            (layer_idx, sp)
            for layer_idx in range(len(g4.layers))
            for sp in _ADAPTED_SUBPATHS
            if not (
                layer_idx >= first_kv_shared
                and sp in ("self_attn.k_proj", "self_attn.v_proj")
            )
        ]
        total = len(tasks)
        with StreamingSafeTensorReader(strands_snap / "model.safetensors") as r_strands:
            for idx, (layer_idx, sp) in enumerate(tasks, start=1):
                prefix = f"layers.{layer_idx}"
                bk = f"{prefix}.{sp}"
                r_target = r_mlp if ".mlp." in bk else r_other
                if r_target <= 0:
                    continue

                st_k = f"model.language_model.{bk}.weight"
                ws = r_strands.read_f32(st_k)
                wq = _dequantize_mlx_linear(g4, layer_idx, sp)
                dw_mx = mx.array(ws - wq, dtype=mx.float32)

                if sp in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                    stat_k = f"{prefix}.attn_in"
                elif sp in ("mlp.gate_proj", "mlp.up_proj"):
                    stat_k = f"{prefix}.mlp_in"
                else:
                    stat_k = bk

                if stat_k in cov_powers:
                    l_pos, l_neg = cov_powers[stat_k]
                    dw_scaled = dw_mx @ mx.array(l_pos, dtype=mx.float32)
                    u, s, vt = fast_exact_top_svd(dw_scaled, rank=r_target)
                    vt_unscaled = np.array(
                        mx.array(vt, dtype=mx.float32) @ mx.array(l_neg, dtype=mx.float32),
                        dtype=np.float32,
                    )
                else:
                    rv = rms[stat_k]
                    d_vec = np.clip(
                        (rv / (np.mean(rv) + 1e-8)) ** ext_alpha, 0.1, 10.0
                    ).astype(np.float32)
                    dw_scaled = dw_mx * mx.array(d_vec[None, :], dtype=mx.float32)
                    u, s, vt = fast_exact_top_svd(dw_scaled, rank=r_target)
                    vt_unscaled = vt / d_vec[None, :]

                # Re-normalize rows of Vt into s so U and Vt stay unit-norm for SVQ quantization
                row_norms = np.linalg.norm(vt_unscaled, axis=1)
                nz = row_norms > 1e-12
                vt_normed = vt_unscaled.copy()
                vt_normed[nz] /= row_norms[nz, None]
                s_adj = s * row_norms

                modules[bk] = SVQLoRAModule(
                    vt=quantize_factor(mx.array(vt_normed), bits=q_bits, group_size=gs),
                    u=quantize_factor(mx.array(u), bits=q_bits, group_size=gs),
                    s=mx.array(s_adj).astype(mx.bfloat16),
                )
                ranks_used[bk] = int(len(s_adj))
                if progress_cb is not None:
                    progress_cb(idx, total, bk)
        del mlx_model
        mx.clear_cache()
    else:
        raise ValueError(f"Unknown extraction method: {ext_method!r}")

    cfg = {
        "format": "svq-lora-v1",
        "preset": preset,
        "method": ext_method,
        "base_model": target_mlx_model,
        "reference_base": str(base_model_dir),
        "reference_decider": str(strands_model_dir),
        "provenance": {
            "base_model": target_mlx_model,
            "base_model_revision": _snapshot_revision(target_snap) if target_snap else None,
            "reference_base": str(base_model_dir),
            "reference_base_revision": _snapshot_revision(base_snap),
            "reference_decider": str(strands_model_dir),
            "reference_decider_revision": _snapshot_revision(strands_snap),
            "calibration_dataset": calib_meta["source"],
            "calibration_dataset_revision": calib_meta["revision"],
        },
        "software_versions": _collect_software_versions(),
        "prompt": dcfg.get("prompt", "strands-chat"),
        "attention_mode": dcfg.get("attention_mode", "prefix_bidir"),
        "pooling": dcfg.get("pooling", "last"),
        "codes": dcfg["codes"],
        "temperature": float(
            temperature if temperature is not None else dcfg["temperature"]
        ),
        "final_logit_softcapping": dcfg.get("final_logit_softcapping", 30.0),
        "max_length_validated": dcfg.get("max_length_validated", 32768),
        "extraction": {
            "method": ext_method,
            "mlp_rank": r_mlp,
            "other_rank": r_other,
            "bits": q_bits,
            "group_size": gs,
            "alpha": ext_alpha,
            "damp": ext_damp,
            "calib_samples": calib_samples if ext_method == "qsvd" else 0,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        },
        "ranks": ranks_used,
    }

    adapter = SVQLoRAAdapter(modules=modules, readout_weight=readout_w, config=cfg)
    adapter.eval()
    adapter.save(output_dir)
    return adapter
