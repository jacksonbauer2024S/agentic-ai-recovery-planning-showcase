"""Unit tests for model fallback in LLMClient, without touching the network."""
from dataclasses import replace
from pathlib import Path

import pytest

from agents.config import settings
from agents.llm import LLMClient, LLMUnavailable


def client(tmp_path: Path, order: list[str]) -> LLMClient:
    c = object.__new__(LLMClient)
    c.cfg = replace(settings(), max_retries=2, max_tokens=100, log_dir=tmp_path / "logs")
    c.role = "modeler"
    c.model = order[0]
    c._order = list(order)
    c._avoid = None
    c._candidates = lambda: []
    return c


def empty_length(limit: int = 100):
    return {"choices": [{"message": {"content": ""}, "finish_reason": "length"}],
            "usage": {"completion_tokens": limit,
                      "completion_tokens_details": {"reasoning_tokens": limit}}}


def answer(model: str = "b"):
    return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 1}}


def test_reasoning_length_falls_back_to_next_model(tmp_path):
    c = client(tmp_path, ["a", "b"])

    def request(path, body=None, timeout=None):
        return empty_length() if body["model"] == "a" else answer()

    c._request = request
    assert c.chat([{"role": "user", "content": "x"}]) == "ok"
    assert c.model == "b"


def test_all_empty_content_is_reported_as_no_usable_reply(tmp_path):
    c = client(tmp_path, ["a"])
    c._request = lambda path, body=None, timeout=None: empty_length()
    with pytest.raises(LLMUnavailable, match="no usable reply") as e:
        c.chat([{"role": "user", "content": "x"}])
    assert "reasoning_tokens=100" in str(e.value)
