"""gemma-decision-mlx: Shared-weight MLX Decision Model & SVQ-LoRA Adapter for Gemma 4 E2B."""

from .prompt import DEFAULT_ANSWER_CODES, encode_question_ids, encode_state_ids
from .schema import (
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionResponse,
    NoulAnswer,
    NoulQuestion,
    Request,
    ScoreAnswer,
    ScoreQuestion,
    Usage,
)

__all__ = [
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DEFAULT_ANSWER_CODES",
    "DecisionEngine",
    "DecisionResponse",
    "EncodedState",
    "NoulAnswer",
    "NoulQuestion",
    "Request",
    "SVQLoRAAdapter",
    "SVQLoRAModule",
    "ScoreAnswer",
    "ScoreQuestion",
    "SharedGemma4Engine",
    "Usage",
    "encode_question_ids",
    "encode_state_ids",
]


def __getattr__(name: str):
    if name in ("SVQLoRAAdapter", "SVQLoRAModule"):
        from . import adapter

        return getattr(adapter, name)
    if name in ("DecisionEngine", "EncodedState", "SharedGemma4Engine"):
        from . import engine

        return getattr(engine, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
