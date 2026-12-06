"""Parallel inference demo: stream Gemma 4 E2B-it responses while running fast decisions
simultaneously on the EXACT same ~3.6 GB shared quantized weights.
"""

from __future__ import annotations

import threading
import time

import mlx.core as mx

from gemma_decision_mlx import SharedGemma4Engine
from gemma_decision_mlx.extract import resolve_hf_snapshot


def main() -> None:
    base_model = str(resolve_hf_snapshot("unsloth/gemma-4-E2B-it-UD-MLX-4bit"))
    engine = SharedGemma4Engine.from_pretrained(base_model, "adapters/balanced")
    print(
        f"Loaded shared model + adapter ({engine.adapter.memory_bytes()/1e6:.1f} MB) | "
        f"active={mx.get_active_memory()/1e6:.1f} MB"
    )

    t0 = time.perf_counter()

    def generate_worker():
        print("\n[LLM Stream Start]")
        for chunk in engine.stream_generate(
            "Write a short 3-sentence summary of why Apple Silicon unified memory helps local AI.",
            max_tokens=120,
            temperature=0.0,
            apply_chat_template=True,
        ):
            print(chunk, end="", flush=True)
        print(f"\n[LLM Stream End @ {(time.perf_counter() - t0)*1000:.0f} ms]")

    def decision_worker():
        time.sleep(0.05)  # Fire right in the middle of LLM generation!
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
                        "urgent": {"type": "noul", "instructions": "Does the customer need an answer today?"},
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
                f"\n  [Decision #{idx} @ {(time.perf_counter() - t0)*1000:.0f} ms ({dt_ms:.1f} ms)] "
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
        f"\nPeak MLX memory across parallel run: {mx.get_peak_memory()/1e6:.1f} MB "
        f"(active: {mx.get_active_memory()/1e6:.1f} MB)"
    )
    engine.close()


if __name__ == "__main__":
    main()
