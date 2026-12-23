"""The LLM provider that writes question stems/explanations. Only the stub exists;
to use a real model, implement `base.LLMProvider` and return it here."""
from __future__ import annotations

from .base import LLMProvider
from .stub import StubLLMProvider


def get_llm_provider() -> LLMProvider:
    return StubLLMProvider()
