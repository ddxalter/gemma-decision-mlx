"""Minimal example: load Unsloth Gemma 4 E2B 4-bit once and run calibrated decisions."""

from __future__ import annotations

from gemma_decision_mlx import Request, SharedGemma4Engine
from gemma_decision_mlx.extract import resolve_hf_snapshot


def main() -> None:
    base_model = str(resolve_hf_snapshot("unsloth/gemma-4-E2B-it-UD-MLX-4bit"))
    engine = SharedGemma4Engine.from_pretrained(base_model, "adapters/balanced")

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
