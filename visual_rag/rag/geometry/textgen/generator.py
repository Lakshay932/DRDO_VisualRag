"""Question text (stem, option labels, explanation) for an already-correct record.

Called by each batch script's `_finalize_record`. Never touches the answer itself:
each distractor's rule tag becomes the explanation of that wrong option, templated
deterministically so explanations stay accurate whichever text model is plugged in
via `providers/`.
"""
from __future__ import annotations

import numpy as np

from providers.base import LLMProvider
from schemas.record import QuestionText

DEFAULT_STEM = (
    "A square sheet of paper is folded along the dotted lines in the direction of the arrows "
    "(figures X, Y, ...) and then punched as shown in the last figure. "
    "Which option shows how the sheet will look when it is fully unfolded?"
)

RULE_EXPLANATIONS: dict[str, str] = {
    "missing_hole": "This option is missing one of the holes that the punch actually produced.",
    "extra_hole": "This option shows an extra hole that the punch would not have produced.",
    "forgot_one_fold": "This option unfolds the sheet as if one of the folds had never been made.",
    "unfolded_as_symmetric": "This option mirrors every hole across every crease, but an off-centre or corner "
                             "fold only doubles the part of the sheet the flap actually covered.",
    "mirrored_pattern": "This option shows the correct hole pattern flipped to the wrong side.",
    "rotated_90": "This option shows the correct hole pattern turned a quarter turn.",
    "one_hole_misplaced": "This option puts one of the holes in its mirror position instead of where it really is.",
}
_DEFAULT_RULE_EXPLANATION = "This option applies an incorrect fold transformation."

OPTION_LETTERS = ["A", "B", "C", "D"]


def assign_option_letters(rng: np.random.Generator) -> list[str]:
    """Shuffle A-D into a random order; by convention the first letter
    returned is the one the caller assigns to the correct answer."""
    letters = list(OPTION_LETTERS)
    rng.shuffle(letters)
    return letters


def build_question_text(
    llm_provider: LLMProvider,
    params: dict,
    correct_letter: str,
    distractor_letters: list[str],
    distractor_rules_in_order: list[str],
    default_stem: str = DEFAULT_STEM,
    rule_explanations: dict[str, str] = RULE_EXPLANATIONS,
    default_rule_explanation: str = _DEFAULT_RULE_EXPLANATION,
) -> QuestionText:
    """distractor_rules_in_order[i] corresponds to distractor_letters[i].

    correct_letter/distractor_letters must already be decided (via
    assign_option_letters) before this is called — letters are fixed when
    the option images are rendered and must not change afterward.

    Args:
        default_stem, rule_explanations, default_rule_explanation: fall
            back to fold_punch's own text when the stub LLM's canned
            response falls through — every pre-existing caller gets
            identical behavior. Other families (e.g. `mirror_water`,
            whose rule names like `"rotated_180"` don't exist in
            fold_punch's `RULE_EXPLANATIONS`) pass their own, so a
            record's explanation text actually describes what happened
            rather than falling back to `_DEFAULT_RULE_EXPLANATION`'s
            fold-specific wording.
    """
    llm_result = llm_provider.generate_text(params, correct_letter, distractor_rules_in_order)

    option_labels = {letter: f"Option {letter}" for letter in OPTION_LETTERS}
    option_labels.update(llm_result.get("option_labels", {}))

    explanation_parts = [llm_result.get("explanation") or f"Option {correct_letter} is correct."]
    for letter, rule in zip(distractor_letters, distractor_rules_in_order):
        explanation_parts.append(
            f"Option {letter}: {rule_explanations.get(rule, default_rule_explanation)}"
        )

    return QuestionText(
        stem=llm_result.get("stem") or default_stem,
        option_labels=option_labels,
        explanation=" ".join(explanation_parts),
    )
