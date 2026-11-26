"""Pydantic schemas shared across SpeakMate AI modules and API endpoints."""

from typing import Literal, Optional
from pydantic import BaseModel, Field, model_validator

DifficultyLevel = Literal["Beginner", "Intermediate", "Advanced"]
LengthOption = Literal["Short", "Medium", "Long", "Custom"]
VocabularyComplexity = Literal["Simple", "Moderate", "Advanced"]


class PassageRequest(BaseModel):
    """User preferences for generating a reading passage."""

    difficulty: DifficultyLevel = "Intermediate"
    topic: str = Field(default="General", min_length=1, max_length=100)
    length: LengthOption = "Medium"
    custom_word_count: Optional[int] = Field(default=None, ge=30, le=600)
    vocabulary_complexity: VocabularyComplexity = "Moderate"

    @model_validator(mode="after")
    def validate_custom_length(self) -> "PassageRequest":
        """Require custom_word_count when length is Custom."""
        if self.length == "Custom" and self.custom_word_count is None:
            raise ValueError("custom_word_count is required when length is 'Custom'.")
        return self


class PassageResponse(BaseModel):
    """Generated reading passage returned by Module 1."""

    title: str
    content: str
    word_count: int
    difficulty: DifficultyLevel
    topic: str
    length: LengthOption
    vocabulary_complexity: VocabularyComplexity


class SubstitutedWord(BaseModel):
    """A word where the spoken transcript differed from the passage."""

    expected: str
    spoken: str


class AudioMetrics(BaseModel):
    """Speech fluency and acoustic metrics extracted via Librosa."""

    duration_seconds: float
    speaking_duration_seconds: float
    words_per_minute: float
    articulation_wpm: float
    pause_count: int
    long_pause_count: int
    total_pause_seconds: float
    pause_ratio: float
    mean_pitch_hz: float
    pitch_std_hz: float
    pitch_range_hz: float
    mean_energy_rms: float
    energy_std_rms: float


class EvaluationReport(BaseModel):
    """Structured speech evaluation report returned by Module 2."""

    original_passage: str
    transcription: str
    expected_word_count: int
    spoken_word_count: int
    accuracy_percent: float
    missing_words: list[str]
    repeated_words: list[str]
    substituted_words: list[SubstitutedWord]
    audio_metrics: AudioMetrics


class FeedbackRequest(BaseModel):
    """Input payload for generating personalized coaching feedback."""

    difficulty: DifficultyLevel = "Intermediate"
    evaluation: EvaluationReport


class FeedbackResponse(BaseModel):
    """Structured coaching feedback returned by Module 3."""

    overall_summary: str
    mistake_explanations: list[str]
    areas_for_improvement: list[str]
    pronunciation_and_fluency_tips: list[str]
    recommended_exercises: list[str]
