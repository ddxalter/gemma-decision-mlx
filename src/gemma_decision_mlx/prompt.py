"""Exact strands-chat prompt formatting and tokenization for Gemma 4."""

from __future__ import annotations

import json
from typing import Any, Optional, Sequence, Union

from .schema import ChoiceQuestion, NoulQuestion, QuestionSpec, ScoreQuestion

# 255 single-token answer codes matching StrandsAgents/strands-decider-E2B-gemma4-v2-2611/decision_config.json
# Note: "GZ" splits into two tokens in Gemma 4's tokenizer and is skipped so the sequence ends at "IV".
DEFAULT_ANSWER_CODES: tuple[str, ...] = tuple(
    c
    for c in (
        [chr(ord("A") + i) for i in range(26)]
        + [
            f"{chr(ord('A') + a)}{chr(ord('A') + b)}"
            for a in range(9)
            for b in range(26)
        ]
    )
    if c != "GZ"
)[:255]

BOS_TOKEN_ID = 2
BOI_TOKEN_ID = 255999
IMAGE_TOKEN_ID = 258880
EOI_TOKEN_ID = 258882


def serialize_state_body(state: Union[str, dict[str, Any], list[Any]]) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, indent=2, ensure_ascii=False)


def format_state_text(state: Union[str, dict[str, Any], list[Any]]) -> str:
    """Format a text-only state using the exact strands-chat template."""
    body = serialize_state_body(state)
    if body:
        return f"<|turn>user\n<state>\n{body}\n</state>\n"
    return "<|turn>user\n<state>\n</state>\n"


def encode_state_ids(
    tokenizer: Any,
    state: Union[str, dict[str, Any], list[Any]],
    image_token_counts: Optional[Sequence[int]] = None,
) -> list[int]:
    """Encode state to token IDs matching Strands Decider v2 bit-for-bit."""
    if not image_token_counts:
        txt = format_state_text(state)
        ids = _encode_no_special(tokenizer, txt)
        return [BOS_TOKEN_ID] + ids

    # Multimodal state: <bos><|turn>user\n<state>\n (<|image><N x <|image|>><image|>\n)* [body\n] </state>\n
    prefix_ids = [BOS_TOKEN_ID] + _encode_no_special(tokenizer, "<|turn>user\n<state>\n")
    nl_ids = _encode_no_special(tokenizer, "\n")
    out = list(prefix_ids)
    for n_soft in image_token_counts:
        out.append(BOI_TOKEN_ID)
        out.extend([IMAGE_TOKEN_ID] * n_soft)
        out.append(EOI_TOKEN_ID)
        out.extend(nl_ids)
    body = serialize_state_body(state)
    if body:
        out.extend(_encode_no_special(tokenizer, f"{body}\n</state>\n"))
    else:
        out.extend(_encode_no_special(tokenizer, "</state>\n"))
    return out


def format_question_text(
    qspec: QuestionSpec,
    codes: Sequence[str] = DEFAULT_ANSWER_CODES,
) -> tuple[str, list[str]]:
    """Format one typed question using the exact strands-chat template.

    Returns (prompt_text, option_codes).
    """
    lines = [f'<question type="{qspec.type}">']
    used_codes: list[str] = []

    if isinstance(qspec, ChoiceQuestion):
        lines.append("Select exactly one option.")
        lines.append(qspec.instructions)
        lines.append("<options>")
        for idx, (opt_name, desc) in enumerate(qspec.criteria.items()):
            code = codes[idx]
            used_codes.append(code)
            if desc:
                lines.append(f"{code}. {opt_name} — {desc}")
            else:
                lines.append(f"{code}. {opt_name}")
    elif isinstance(qspec, NoulQuestion):
        lines.append("Decide whether the statement is true of the state.")
        lines.append(qspec.instructions)
        lines.append("<options>")
        crit = qspec.criteria or {}
        f_desc = crit.get("false") or "the statement does not hold for this state"
        t_desc = crit.get("true") or "the statement holds for this state"
        used_codes = [codes[0], codes[1]]
        lines.append(f"{codes[0]}. false — {f_desc}")
        lines.append(f"{codes[1]}. true — {t_desc}")
    elif isinstance(qspec, ScoreQuestion):
        lines.append(
            "Rate the state against the ordered levels below (lowest first)."
        )
        lines.append(qspec.instructions)
        lines.append("<options>")
        for idx, label in enumerate(qspec.criteria):
            code = codes[idx]
            used_codes.append(code)
            lines.append(f"{code}. {idx} — {label}")
    else:
        raise TypeError(f"Unsupported question spec: {type(qspec)}")

    lines.append("</options>")
    lines.append("Answer with the code of one option.")
    lines.append("</question><turn|>\n<|turn>model\n")
    return "\n".join(lines), used_codes


def encode_question_ids(
    tokenizer: Any,
    qspec: QuestionSpec,
    codes: Sequence[str] = DEFAULT_ANSWER_CODES,
) -> tuple[list[int], list[str]]:
    """Encode a question to token IDs and its ordered answer codes."""
    text, used_codes = format_question_text(qspec, codes=codes)
    return _encode_no_special(tokenizer, text), used_codes


def _encode_no_special(tokenizer: Any, text: str) -> list[int]:
    """Support both HuggingFace `tokenizers.Tokenizer` and `transformers` / `mlx_lm` tokenizers."""
    # mlx_lm TokenizerWrapper exposes `_tokenizer` or `encode(..., add_special_tokens=False)`
    if hasattr(tokenizer, "encode"):
        try:
            out = tokenizer.encode(text, add_special_tokens=False)
        except TypeError:
            out = tokenizer.encode(text)
        if hasattr(out, "ids"):
            return list(out.ids)
        return list(out)
    raise TypeError(f"Unsupported tokenizer object: {type(tokenizer)}")
