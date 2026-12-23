"""Single source of truth for a generated/digitized question record.

Every component (engines, renderers, distractors, textgen, and the RAG
ingest/normalize steps that read the JSONL) works against this schema — do not
duplicate field definitions elsewhere.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from uuid import UUID, uuid4

from pydantic import BaseModel, Field


class Family(str, Enum):
    """Which question family a record belongs to. All three are
    implemented: `engine/fold_punch/`, `engine/mirror_water/`,
    `engine/rotation_series/`."""

    FOLD_PUNCH = "fold_punch"
    MIRROR_WATER = "mirror_water"
    ROTATION_SERIES = "rotation_series"


class ExamStyle(str, Enum):
    """Which real exam's question style/tone a record is framed to match."""

    SSC = "SSC"
    UPSC = "UPSC"
    CAT = "CAT"
    DRDO_PILOT = "DRDO_pilot"
    GENERIC = "generic"


class Source(str, Enum):
    """Where a record's content originated: procedurally generated, or
    digitized from a scanned exam book."""

    SYNTHETIC = "synthetic"
    SCANNED_BOOK = "scanned_book"


class ImagePaths(BaseModel):
    """Question image plus each option image (A-D), by option label."""

    question: str
    options: dict[str, str] = Field(default_factory=dict)


class QuestionText(BaseModel):
    """The LLM/template-generated text for a record: the question stem,
    a display label per option letter, and the answer explanation (which
    cites each distractor's rule — see `textgen/generator.py`)."""

    stem: str
    option_labels: dict[str, str] = Field(default_factory=dict)
    explanation: str


class Verification(BaseModel):
    """Reserved for an independent vision-model solve check. Not used in this
    project: answers are computed by the geometry engines, so all fields are None."""

    vlm_model: str | None = None
    vlm_answer: str | None = None
    agree: bool | None = None
    verified_at: datetime | None = None


class Record(BaseModel):
    """One complete, persisted question: realized generation params, image
    paths, the four options and which is correct, verification metadata,
    and display text. The single source of truth every pipeline component
    reads or writes — nothing communicates through ad-hoc dicts."""

    question_id: UUID = Field(default_factory=uuid4)
    family: Family
    sub_type: str
    # 1 = easiest, 5 = hardest — see each family's engine (fold_punch: geometry.difficulty_of).
    difficulty: int = Field(ge=1, le=5)
    # The exact realized generation recipe (fold steps, punch points, etc.)
    # — sufficient to re-derive answer_points byte-for-byte via
    # the family's engine (fold_punch: engine.fold_punch.geometry.from_params).
    params: dict = Field(default_factory=dict)
    image_paths: ImagePaths
    correct_option: str
    # distractor_rules[i] is the rule tag for whichever option letter is at
    # position i in the record's distractor letters (see each batch script's
    # _finalize_record).
    distractor_rules: list[str] = Field(default_factory=list)
    exam_style: ExamStyle = ExamStyle.GENERIC
    text: QuestionText
    tags: list[str] = Field(default_factory=list)
    embedding_text: str = ""
    verification: Verification = Field(default_factory=Verification)
    source: Source = Source.SYNTHETIC
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    version: int = 1
