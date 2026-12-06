"""Unit tests for Strands-compatible schema and strands-chat prompt formatting."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Optional

import pytest
from tokenizers import Tokenizer

from gemma_decision_mlx.prompt import (
    DEFAULT_ANSWER_CODES,
    encode_question_ids,
    encode_state_ids,
)
from gemma_decision_mlx.schema import (
    ChoiceAnswer,
    NoulAnswer,
    Request,
    ScoreAnswer,
    build_answer,
)


def _find_cached_snapshot(repo_id: str) -> Optional[Path]:
    hub = (
        Path(os.environ["HF_HUB_CACHE"]).expanduser()
        if os.environ.get("HF_HUB_CACHE")
        else (
            Path(os.environ["HF_HOME"]).expanduser() / "hub"
            if os.environ.get("HF_HOME")
            else Path.home() / ".cache/huggingface/hub"
        )
    )
    snaps = sorted((hub / f"models--{repo_id.replace('/', '--')}" / "snapshots").glob("*"))
    return snaps[-1] if snaps else None


STRANDS_SNAP = _find_cached_snapshot("StrandsAgents/strands-decider-E2B-gemma4-v2-2611")
STRANDS_DIRS = [str(STRANDS_SNAP)] if STRANDS_SNAP else []


def test_default_answer_codes_match_strands_config():
    assert len(DEFAULT_ANSWER_CODES) == 255
    assert DEFAULT_ANSWER_CODES[0] == "A"
    assert DEFAULT_ANSWER_CODES[25] == "Z"
    assert DEFAULT_ANSWER_CODES[26] == "AA"
    assert DEFAULT_ANSWER_CODES[-1] == "IV"
    if STRANDS_DIRS:
        with open(f"{STRANDS_DIRS[0]}/decision_config.json") as f:
            cfg = json.load(f)
        assert list(DEFAULT_ANSWER_CODES) == cfg["codes"]


def test_schema_answer_calculations():
    req = Request.model_validate(
        {
            "state": "Help! My payouts have been failing for 3 days!",
            "questions": {
                "is_urgent": {"type": "noul", "instructions": "Does this convey urgency?"},
                "team": {
                    "type": "choice",
                    "instructions": "Which team should handle this?",
                    "criteria": {"billing": None, "sales": None, "retail": None},
                },
                "frustration": {
                    "type": "score",
                    "instructions": "How frustrated?",
                    "criteria": ["calm", "frustrated", "very angry"],
                },
            },
        }
    )

    noul_ans = build_answer(req.questions["is_urgent"], [0.071, 0.929])
    assert isinstance(noul_ans, NoulAnswer)
    assert math.isclose(noul_ans.noul, 0.929, rel_tol=1e-6)

    choice_ans = build_answer(req.questions["team"], [0.979, 0.010, 0.011])
    assert isinstance(choice_ans, ChoiceAnswer)
    assert choice_ans.choice == "billing"
    assert math.isclose(choice_ans.confidence, (3 * 0.979 - 1) / 2, rel_tol=1e-6)

    score_ans = build_answer(req.questions["frustration"], [0.013, 0.714, 0.273])
    assert isinstance(score_ans, ScoreAnswer)
    assert math.isclose(score_ans.score, 1.26, abs_tol=1e-3)
    assert math.isclose(score_ans.confidence, 0.533, abs_tol=2e-3)


@pytest.mark.skipif(not STRANDS_DIRS, reason="Local Strands snapshot not found")
def test_prompt_exact_match_all_490_golden_vectors():
    snap = STRANDS_DIRS[0]
    tok = Tokenizer.from_file(f"{snap}/tokenizer.json")
    with open(f"{snap}/golden_vectors.jsonl") as f:
        rows = [json.loads(line) for line in f]

    text_states_checked = 0
    image_states_checked = 0
    questions_checked = 0

    for idx, row in enumerate(rows):
        req = Request.model_validate(row["request"])
        if not row.get("images"):
            ids = encode_state_ids(tok, req.state)
            assert ids == row["state_ids"], f"State mismatch at row {idx}"
            text_states_checked += 1
        else:
            # Count soft image tokens per image in golden state_ids
            counts = []
            cur = 0
            in_img = False
            for tid in row["state_ids"]:
                if tid == 255999:
                    in_img = True
                    cur = 0
                elif tid == 258882:
                    counts.append(cur)
                    in_img = False
                elif in_img and tid == 258880:
                    cur += 1
            ids = encode_state_ids(tok, req.state, image_token_counts=counts)
            assert ids == row["state_ids"], f"Image state mismatch at row {idx}"
            image_states_checked += 1

        for qname, qdata in row["questions"].items():
            q_ids, codes = encode_question_ids(tok, req.questions[qname])
            assert q_ids == qdata["question_ids"], f"Question mismatch at row {idx}, q={qname}"
            assert codes == qdata["codes"], f"Codes mismatch at row {idx}, q={qname}"
            questions_checked += 1

    assert text_states_checked == 430
    assert image_states_checked == 60
    assert questions_checked == 1426
