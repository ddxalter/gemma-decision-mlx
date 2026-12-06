"""Strands Decider v2 compatible request and response schemas."""

from __future__ import annotations

import math
from typing import Any, Literal, Optional, Union

from pydantic import BaseModel, Field, field_validator, model_validator


class ChoiceQuestion(BaseModel):
    type: Literal["choice"] = "choice"
    instructions: str
    criteria: dict[str, Optional[str]]

    @field_validator("criteria")
    @classmethod
    def _validate_criteria(cls, v: dict[str, Optional[str]]) -> dict[str, Optional[str]]:
        if not (2 <= len(v) <= 255):
            raise ValueError(f"choice criteria must have 2..255 options, got {len(v)}")
        return v


class NoulQuestion(BaseModel):
    type: Literal["noul"] = "noul"
    instructions: str
    criteria: Optional[dict[str, Optional[str]]] = None

    @field_validator("criteria")
    @classmethod
    def _validate_criteria(
        cls, v: Optional[dict[str, Optional[str]]]
    ) -> Optional[dict[str, Optional[str]]]:
        if v is not None:
            bad = set(v.keys()) - {"true", "false"}
            if bad:
                raise ValueError(f"noul criteria keys must be 'true'/'false', got {bad}")
        return v


class ScoreQuestion(BaseModel):
    type: Literal["score"] = "score"
    instructions: str
    criteria: list[str]

    @field_validator("criteria")
    @classmethod
    def _validate_criteria(cls, v: list[str]) -> list[str]:
        if not (2 <= len(v) <= 10):
            raise ValueError(f"score criteria must have 2..10 levels, got {len(v)}")
        return v


QuestionSpec = Union[ChoiceQuestion, NoulQuestion, ScoreQuestion]


class Request(BaseModel):
    state: Union[str, dict[str, Any], list[Any]]
    questions: dict[str, QuestionSpec]
    images: list[str] = Field(default_factory=list)

    @field_validator("questions")
    @classmethod
    def _validate_questions(
        cls, v: dict[str, QuestionSpec]
    ) -> dict[str, QuestionSpec]:
        if not v:
            raise ValueError("Request must contain at least one question")
        return v

    @model_validator(mode="before")
    @classmethod
    def _parse_question_union(cls, data: Any) -> Any:
        if isinstance(data, dict) and isinstance(data.get("questions"), dict):
            parsed = {}
            for qname, qspec in data["questions"].items():
                if isinstance(qspec, dict):
                    qtype = qspec.get("type")
                    if qtype == "choice":
                        parsed[qname] = ChoiceQuestion.model_validate(qspec)
                    elif qtype == "noul":
                        parsed[qname] = NoulQuestion.model_validate(qspec)
                    elif qtype == "score":
                        parsed[qname] = ScoreQuestion.model_validate(qspec)
                    else:
                        raise ValueError(f"Unknown question type: {qtype!r}")
                else:
                    parsed[qname] = qspec
            data = dict(data)
            data["questions"] = parsed
        return data


class ChoiceAnswer(BaseModel):
    type: Literal["choice"] = "choice"
    choice: str
    probabilities: dict[str, float]
    confidence: float


class NoulAnswer(BaseModel):
    type: Literal["noul"] = "noul"
    noul: float


class ScoreAnswer(BaseModel):
    type: Literal["score"] = "score"
    score: float
    probabilities: list[float]
    legend: list[str]
    confidence: float


Answer = Union[ChoiceAnswer, NoulAnswer, ScoreAnswer]


class Usage(BaseModel):
    state_tokens: int
    question_tokens: int
    total_tokens: int


class DecisionResponse(BaseModel):
    model: str
    answers: dict[str, Answer]
    usage: Usage
    latency_ms: float


def compute_choice_confidence(probs: list[float]) -> float:
    """Strands Decider choice confidence: (N * max(p) - 1) / (N - 1)."""
    n = len(probs)
    if n <= 1:
        return 1.0
    return max(0.0, min(1.0, (n * max(probs) - 1.0) / (n - 1.0)))


def compute_score_metrics(probs: list[float]) -> tuple[float, float]:
    """Strands Decider score expected level and confidence: 1 - std / ((L - 1) / 2)."""
    levels = len(probs)
    mean = sum(i * p for i, p in enumerate(probs))
    var = sum(((i - mean) ** 2) * p for i, p in enumerate(probs))
    std = math.sqrt(max(0.0, var))
    max_std = (levels - 1) / 2.0
    conf = 1.0 - (std / max_std) if max_std > 0 else 1.0
    return mean, max(0.0, min(1.0, conf))


def build_answer(qspec: QuestionSpec, probs: list[float]) -> Answer:
    """Convert raw option probabilities into a typed Strands answer object."""
    if isinstance(qspec, ChoiceQuestion):
        names = list(qspec.criteria.keys())
        prob_map = {name: float(p) for name, p in zip(names, probs, strict=True)}
        best_idx = max(range(len(probs)), key=lambda i: probs[i])
        return ChoiceAnswer(
            choice=names[best_idx],
            probabilities=prob_map,
            confidence=compute_choice_confidence(probs),
        )
    if isinstance(qspec, NoulQuestion):
        # Code A = false, Code B = true
        return NoulAnswer(noul=float(probs[1]))
    if isinstance(qspec, ScoreQuestion):
        expected, conf = compute_score_metrics(probs)
        return ScoreAnswer(
            score=expected,
            probabilities=[float(p) for p in probs],
            legend=list(qspec.criteria),
            confidence=conf,
        )
    raise TypeError(f"Unsupported question spec: {type(qspec)}")
