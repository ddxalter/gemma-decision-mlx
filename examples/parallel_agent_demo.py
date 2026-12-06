"""Parallel inference demo: stream Gemma 4 E2B-it responses while running fast decisions
concurrently on the same ~3.6 GB shared quantized weights.

Usage:
    python examples/parallel_agent_demo.py
    ADAPTER_SOURCE="<hf-user>/gemma-4-E2B-it-UD-MLX-4bit-decision" ADAPTER_SUBFOLDER="balanced" python examples/parallel_agent_demo.py
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import mlx.core as mx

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


def main() -> None:
    adapter_source, subfolder = _default_adapter_args()
    engine = SharedGemma4Engine.from_pretrained(
        BASE_MODEL,
        adapter_source,
        adapter_subfolder=subfolder,
        base_revision=BASE_REVISION,
    )
    print(
        f"Loaded shared model + adapter ({engine.adapter.memory_bytes() / 1e6:.1f} MB) | "
        f"active={mx.get_active_memory() / 1e6:.1f} MB"
    )

    t0 = time.perf_counter()

    def generate_worker() -> None:
        print("\n[LLM Stream Start]")
        for chunk in engine.stream_generate(
            "Write a short 3-sentence summary of why Apple Silicon unified memory helps local AI.",
            max_tokens=120,
            temperature=0.0,
            apply_chat_template=True,
        ):
            print(chunk, end="", flush=True)
        print(f"\n[LLM Stream End @ {(time.perf_counter() - t0) * 1000:.0f} ms]")

    def decision_worker() -> None:
        time.sleep(0.05)  # Fire mid-generation
        samples = [
            "Help! My payouts have been failing for 3 days!",
            "Could I get a quote for 500 enterprise seats next quarter?",
            "I want to delete all my personal data under GDPR.",
        ]
        for idx, text in enumerate(samples, 1):
            t_req = time.perf_counter()
            resp = engine.decide(
                {
                    "state": text,
                    "questions": {
                        "urgent": {
                            "type": "noul",
                            "instructions": "Does the customer need an answer today?",
                        },
                        "route": {
                            "type": "choice",
                            "instructions": "Which team should handle this message?",
                            "criteria": {
                                "billing": "payments and payouts",
                                "sales": "pricing and quotes",
                                "privacy": "data deletion and GDPR",
                                "technical": "bugs and outages",
                            },
                        },
                    },
                }
            )
            dt_ms = (time.perf_counter() - t_req) * 1000.0
            print(
                f"\n  [Decision #{idx} @ {(time.perf_counter() - t0) * 1000:.0f} ms ({dt_ms:.1f} ms)] "
                f"urgent={resp.answers['urgent'].noul:.3f}, "
                f"route={resp.answers['route'].choice} (conf={resp.answers['route'].confidence:.3f})"
            )

    t_gen = threading.Thread(target=generate_worker)
    t_dec = threading.Thread(target=decision_worker)
    t_gen.start()
    t_dec.start()
    t_gen.join()
    t_dec.join()

    print(
        f"\nPeak MLX memory across parallel run: {mx.get_peak_memory() / 1e6:.1f} MB "
        f"(active: {mx.get_active_memory() / 1e6:.1f} MB)"
    )
    engine.close()


if __name__ == "__main__":
    main()
