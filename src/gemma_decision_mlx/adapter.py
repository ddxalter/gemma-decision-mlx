"""SVQ-LoRA (SVD-Normalized Quantized LoRA) adapter format and runtime ops.

In SVQ-LoRA, each adapted linear weight delta is factorized as:

    dW ≈ U @ diag(s) @ Vt

where U (out_dim, r) and Vt (r, in_dim) have orthonormal columns/rows with uniform
dynamic range across all rank dimensions, and s (r,) stores the exact singular values
in bf16/fp32. Quantizing U and Vt separately from s eliminates dynamic-range collapse
when sigma_1 >> sigma_r, making 4-bit and 8-bit group-quantized LoRA nearly lossless
while keeping memory overhead to ~1.5%–3% of the 4-bit base model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Union

import mlx.core as mx
import mlx.nn as nn

from .prompt import DEFAULT_ANSWER_CODES


@dataclass(frozen=True)
class QuantizedFactor:
    weight: mx.array
    scales: mx.array
    biases: mx.array
    group_size: int
    bits: int

    @property
    def nbytes(self) -> int:
        return self.weight.nbytes + self.scales.nbytes + self.biases.nbytes

    def matmul_t(self, x: mx.array) -> mx.array:
        return mx.quantized_matmul(
            x,
            self.weight,
            self.scales,
            self.biases,
            transpose=True,
            group_size=self.group_size,
            bits=self.bits,
        )


@dataclass(frozen=True)
class DenseFactor:
    weight: mx.array

    @property
    def nbytes(self) -> int:
        return self.weight.nbytes

    def matmul_t(self, x: mx.array) -> mx.array:
        return x @ self.weight.T


Factor = Union[QuantizedFactor, DenseFactor]


@dataclass(frozen=True)
class SVQLoRAModule:
    vt: Factor  # (r, in_dim)
    u: Factor   # (out_dim, r)
    s: Optional[mx.array] = None  # (r,)

    @property
    def nbytes(self) -> int:
        return self.vt.nbytes + self.u.nbytes + (self.s.nbytes if self.s is not None else 0)

    def delta(self, x: mx.array) -> mx.array:
        h = self.vt.matmul_t(x)
        if self.s is not None:
            h = h * self.s
        return self.u.matmul_t(h)


def quantize_factor(
    mat: mx.array,
    bits: Optional[int],
    group_size: int = 64,
) -> Factor:
    """Quantize a 2D factor along its last axis if compatible with MLX affine quant."""
    mat = mat.astype(mx.bfloat16)
    if bits is None:
        return DenseFactor(mat)
    last_dim = mat.shape[-1]
    # MLX affine quantization requires last_dim % group_size == 0 and group_size in (32, 64, 128)
    gs = group_size
    if last_dim < 32 or (last_dim % 32 != 0):
        return DenseFactor(mat)
    if last_dim % gs != 0:
        gs = 32
    w, sc, bi = mx.quantize(mat, group_size=gs, bits=bits)
    return QuantizedFactor(weight=w, scales=sc, biases=bi, group_size=gs, bits=bits)


class SVQLoRAAdapter:
    """Memory-efficient SVQ-LoRA adapter + 255-code readout head."""

    def __init__(
        self,
        modules: dict[str, SVQLoRAModule],
        readout_weight: mx.array,
        config: dict[str, Any],
    ):
        self.modules = modules
        self.readout_weight = readout_weight  # (255, hidden_size)
        self.config = config
        self.codes: list[str] = list(config.get("codes", DEFAULT_ANSWER_CODES))
        self.code_to_idx: dict[str, int] = {c: i for i, c in enumerate(self.codes)}
        self.temperature: float = float(config.get("temperature", 1.5456))
        self.final_logit_softcapping: Optional[float] = config.get(
            "final_logit_softcapping", 30.0
        )

    def apply(self, base_linear: nn.Module, x: mx.array, key: str) -> mx.array:
        """Compute base_linear(x) + SVQ-LoRA delta(x) without mutating base_linear."""
        y = base_linear(x)
        mod = self.modules.get(key)
        if mod is not None:
            y = y + mod.delta(x)
        return y

    def eval(self) -> None:
        arrays: list[mx.array] = [self.readout_weight]
        for mod in self.modules.values():
            for f in (mod.vt, mod.u):
                if isinstance(f, QuantizedFactor):
                    arrays.extend([f.weight, f.scales, f.biases])
                else:
                    arrays.append(f.weight)
            if mod.s is not None:
                arrays.append(mod.s)
        mx.eval(*arrays)

    def memory_bytes(self) -> int:
        return self.readout_weight.nbytes + sum(m.nbytes for m in self.modules.values())

    def summary(self) -> dict[str, Any]:
        total = self.memory_bytes()
        readout_b = self.readout_weight.nbytes
        return {
            "num_modules": len(self.modules),
            "readout_bytes": readout_b,
            "adapter_bytes": total - readout_b,
            "total_bytes": total,
            "total_mb": round(total / 1e6, 2),
            "temperature": self.temperature,
            "final_logit_softcapping": self.final_logit_softcapping,
            "format": self.config.get("format", "svq-lora-v1"),
        }

    def save(self, directory: Union[str, Path]) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)

        tensors: dict[str, mx.array] = {"readout.weight": self.readout_weight}
        module_meta: dict[str, dict[str, Any]] = {}

        for key, mod in sorted(self.modules.items()):
            meta: dict[str, Any] = {}
            for name, fac in (("vt", mod.vt), ("u", mod.u)):
                if isinstance(fac, QuantizedFactor):
                    tensors[f"{key}.{name}.weight"] = fac.weight
                    tensors[f"{key}.{name}.scales"] = fac.scales
                    tensors[f"{key}.{name}.biases"] = fac.biases
                    meta[name] = {
                        "quantized": True,
                        "bits": fac.bits,
                        "group_size": fac.group_size,
                    }
                else:
                    tensors[f"{key}.{name}.weight"] = fac.weight
                    meta[name] = {"quantized": False}
            if mod.s is not None:
                tensors[f"{key}.s"] = mod.s
                meta["has_s"] = True
            else:
                meta["has_s"] = False
            module_meta[key] = meta

        cfg = dict(self.config)
        cfg.setdefault("format", "svq-lora-v1")
        cfg["codes"] = self.codes
        cfg["temperature"] = self.temperature
        cfg["final_logit_softcapping"] = self.final_logit_softcapping
        cfg["modules"] = module_meta
        cfg["stats"] = self.summary()

        mx.save_safetensors(str(out_dir / "adapter.safetensors"), tensors)
        with open(out_dir / "adapter_config.json", "w") as f:
            json.dump(cfg, f, indent=2)
        return out_dir

    @classmethod
    def load(
        cls,
        directory_or_repo: Union[str, Path],
        *,
        subfolder: Optional[str] = None,
        revision: Optional[str] = None,
    ) -> "SVQLoRAAdapter":
        """Load an SVQ-LoRA adapter from a local directory or a Hugging Face Hub repo ID.

        Examples:
            SVQLoRAAdapter.load("adapters/balanced")
            SVQLoRAAdapter.load("hf_release", subfolder="balanced")
            SVQLoRAAdapter.load("<user>/gemma-4-E2B-it-UD-MLX-4bit-decision", subfolder="balanced")
        """
        in_dir = _resolve_adapter_dir(
            directory_or_repo, subfolder=subfolder, revision=revision
        )
        with open(in_dir / "adapter_config.json") as f:
            cfg = json.load(f)
        tensors = mx.load(str(in_dir / "adapter.safetensors"))
        readout_weight = tensors["readout.weight"]

        modules: dict[str, SVQLoRAModule] = {}
        for key, meta in cfg["modules"].items():
            factors: dict[str, Factor] = {}
            for name in ("vt", "u"):
                fmeta = meta[name]
                if fmeta.get("quantized"):
                    factors[name] = QuantizedFactor(
                        weight=tensors[f"{key}.{name}.weight"],
                        scales=tensors[f"{key}.{name}.scales"],
                        biases=tensors[f"{key}.{name}.biases"],
                        group_size=int(fmeta["group_size"]),
                        bits=int(fmeta["bits"]),
                    )
                else:
                    factors[name] = DenseFactor(tensors[f"{key}.{name}.weight"])
            s = tensors[f"{key}.s"] if meta.get("has_s") else None
            modules[key] = SVQLoRAModule(vt=factors["vt"], u=factors["u"], s=s)

        adapter = cls(modules=modules, readout_weight=readout_weight, config=cfg)
        adapter.eval()
        return adapter


def _resolve_adapter_dir(
    directory_or_repo: Union[str, Path],
    *,
    subfolder: Optional[str] = None,
    revision: Optional[str] = None,
) -> Path:
    local = Path(directory_or_repo).expanduser()
    if subfolder:
        candidate = local / subfolder
        if (candidate / "adapter_config.json").is_file():
            return candidate
    if (local / "adapter_config.json").is_file():
        return local

    # Fallback: resolve from Hugging Face Hub (uses local cache first, downloads if online)
    from huggingface_hub import snapshot_download

    allow_patterns = (
        [f"{subfolder}/adapter.safetensors", f"{subfolder}/adapter_config.json"]
        if subfolder
        else ["adapter.safetensors", "adapter_config.json"]
    )
    snap = Path(
        snapshot_download(
            repo_id=str(directory_or_repo),
            revision=revision,
            allow_patterns=allow_patterns,
        )
    )
    target = snap / subfolder if subfolder else snap
    if not (target / "adapter_config.json").is_file():
        raise FileNotFoundError(
            f"adapter_config.json not found in {target} "
            f"(directory_or_repo={directory_or_repo!r}, subfolder={subfolder!r})"
        )
    return target
