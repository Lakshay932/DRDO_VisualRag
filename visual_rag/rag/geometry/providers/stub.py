"""Canned-output stub providers. Default until a real backend is wired in."""
from __future__ import annotations

from .base import LLMProvider


class StubLLMProvider(LLMProvider):
    """Canned LLM: always returns the same placeholder stem/labels/
    explanation, ignoring its inputs. Exercises the text-gen plumbing
    without requiring a real model."""

    name = "stub-llm"

    def generate_text(
        self,
        params: dict,
        correct_option: str,
        distractor_rules: list[str],
    ) -> dict:
        """Always return the same placeholder text, ignoring the inputs
        (see class docstring)."""
        return {
            "stem": "Stub question stem.",
            "option_labels": {label: f"Option {label}" for label in ("A", "B", "C", "D")},
            "explanation": "Stub explanation.",
        }
