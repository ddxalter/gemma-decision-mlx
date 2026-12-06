"""Multimodal decision example: share mlx_vlm's vision tower + quantized decoder for image states.

Usage:
    python examples/multimodal_decision.py [path/to/image.png]
"""

from __future__ import annotations

import base64
import io
import os
import sys
from pathlib import Path

from PIL import Image

from gemma_decision_mlx import SharedGemma4Engine

BASE_MODEL = "unsloth/gemma-4-E2B-it-UD-MLX-4bit"
BASE_REVISION = "4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb"


def _default_adapter_args() -> tuple[str, str | None]:
    if os.environ.get("ADAPTER_SOURCE"):
        return os.environ["ADAPTER_SOURCE"], os.environ.get("ADAPTER_SUBFOLDER")
    for local in ("hf_release/balanced", "adapters/balanced"):
        if (Path(local) / "adapter_config.json").is_file():
            return local, None
    return "hf_release", "balanced"


def _load_image_b64() -> str:
    if len(sys.argv) > 1:
        return base64.b64encode(Path(sys.argv[1]).read_bytes()).decode()
    # Synthetic fallback image if no path is supplied
    buf = io.BytesIO()
    Image.new("RGB", (224, 224), color=(220, 20, 20)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    adapter_source, subfolder = _default_adapter_args()
    engine = SharedGemma4Engine.from_pretrained(
        BASE_MODEL,
        adapter_source,
        adapter_subfolder=subfolder,
        base_revision=BASE_REVISION,
        multimodal=True,
    )

    resp = engine.decide(
        {
            "state": "Inspect the attached image.",
            "images": [_load_image_b64()],
            "questions": {
                "dominant_color": {
                    "type": "choice",
                    "instructions": "Which color dominates this image?",
                    "criteria": {"red": None, "blue": None, "green": None},
                }
            },
        }
    )
    print(resp.model_dump_json(indent=2))
    engine.close()


if __name__ == "__main__":
    main()
