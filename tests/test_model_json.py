"""Tests for parsing model replies that contain broken Unicode escapes."""

import json

import pytest

from rag_eval_lab import model_json


def test_lone_surrogate_is_replaced_so_the_text_can_be_encoded() -> None:
    """A real qwen3:8b reply contained a lone `\\udcac`, which crashed the judge request."""
    reply = '{"answer": "uses \\udcac here", "items": ["\\ud800"], "\\udcac": 1}'

    parsed = model_json.loads(reply)

    assert parsed == {"answer": "uses � here", "items": ["�"], "�": 1}
    json.dumps(parsed, ensure_ascii=False).encode("utf-8")


def test_valid_surrogate_pairs_and_other_values_are_kept() -> None:
    parsed = model_json.loads('{"emoji": "\\ud83d\\ude00", "n": 2, "ok": true, "x": null}')

    assert parsed == {"emoji": "😀", "n": 2, "ok": True, "x": None}


def test_invalid_json_raises_like_json_loads() -> None:
    with pytest.raises(json.JSONDecodeError):
        model_json.loads("not json")
