"""Unit tests for ArchAgent schemas and offline config guardrails."""

from __future__ import annotations

import pytest

from archagent.config import Settings
from archagent.schemas import UIParameters


def test_offline_url_guard_accepts_localhost():
    s = Settings(ollama_base_url="http://localhost:11434")
    assert s.ollama_base_url == "http://localhost:11434"
    s2 = Settings(ollama_base_url="http://127.0.0.1:11434/")
    assert s2.ollama_base_url == "http://127.0.0.1:11434"


def test_offline_url_guard_rejects_external_host():
    with pytest.raises(ValueError, match="offline"):
        Settings(ollama_base_url="https://api.openai.com/v1")


def test_ui_parameters_multifloor_range():
    ui = UIParameters()
    assert ui.floors == 1
    assert ui.llm_model == "llama3.1:8b"
    assert UIParameters(floors=2).floors == 2
    assert UIParameters(floors=3).floors == 3
    with pytest.raises(ValueError):
        UIParameters(floors=4)
