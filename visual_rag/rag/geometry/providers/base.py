"""Abstract interface for the model that writes question text (stem, option
labels, explanation). Callers depend only on this interface; `providers/factory.py`
returns the implementation in use (currently the deterministic stub).
"""
from __future__ import annotations

from abc import ABC, abstractmethod


class LLMProvider(ABC):
    """LLM used to write stem, option labels, and explanation from a structured record."""

    name: str

    @abstractmethod
    def generate_text(
        self,
        params: dict,
        correct_option: str,
        distractor_rules: list[str],
    ) -> dict:
        """Return {"stem": str, "option_labels": dict[str, str], "explanation": str}."""
