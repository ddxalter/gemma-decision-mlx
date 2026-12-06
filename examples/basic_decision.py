"""Minimal example: load unsloth/gemma-4-E2B-it-UD-MLX-4bit once and run calibrated decisions.

Usage:
    python examples/basic_decision.py
    ADAPTER_SOURCE="<hf-user>/gemma-4-E2B-it-UD-MLX-4bit-decision" ADAPTER_SUBFOLDER="balanced" python examples/basic_decision.py
"""

from __future__ import annotations

import os
from pathlib import Path

from gemma_decision_mlx import Request, SharedGemma4Engine

BASE_MODEL = "unsloth/gemma-4-E2B-it-UD-MLX-4bit"
BASE_REVISION = "4d0996cddd2f1fd9a28a9c76643b5a2bdbb51feb"


def _default_adapter_args() -> tuple[str, str | None]:
    if os.environ.get("ADAPTER_SOURCE"):
        return os.environ["ADAPTER_SOURCE"], os.environ.get("ADAPTER_SUBFOLDER")
    for local in ("hf_release/balanced", "adapters/balanced"):
        if (Path(local) / "adapter_config.json").is_file():
            return local, None
    return "hf_release", "balanced"


def main() -> None:
    adapter_source, subfolder = _default_adapter_args()
    engine = SharedGemma4Engine.from_pretrained(
        BASE_MODEL,
        adapter_source,
        adapter_subfolder=subfolder,
        base_revision=BASE_REVISION,
    )

    req = Request.model_validate(
        {
            "state": (
                "My integration keeps failing with a 401 since we rotated our API key. "
                "Production webhooks are backed up. Please help."
            ),
            "questions": {
                "team": {
                    "type": "choice",
                    "instructions": "Which team should handle this request?",
                    "criteria": {
                        "billing": "Charges and refunds",
                        "support": "Technical integration errors",
                        "sales": "Questions about buying a product",
                    },
                },
                "urgent": {
                    "type": "noul",
                    "instructions": "Is the customer blocked right now?",
                },
                "frustration": {
                    "type": "score",
                    "instructions": "How frustrated is the customer?",
                    "criteria": ["calm", "mildly annoyed", "frustrated", "angry"],
                },
            },
        }
    )

    resp = engine.decide(req)
    print(resp.model_dump_json(indent=2))
    engine.close()


if __name__ == "__main__":
    main()
