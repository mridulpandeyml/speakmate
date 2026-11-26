"""Tests for Streamlit frontend standalone (direct) mode and secrets resolution."""

import io
import numpy as np
import soundfile as sf

from backend.config import Settings
from backend.schemas import FeedbackResponse, PassageResponse
from frontend import app as frontend_app


class _FakeWhisperModel:
    def transcribe(self, audio: np.ndarray, language: str = "en", fp16: bool = False) -> dict:
        return {"text": "Practice makes speech clearer every day."}


def _sample_wav_bytes() -> bytes:
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 165.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_build_runtime_settings_reads_st_secrets(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "your_cohere_api_key_here")
    monkeypatch.setattr(
        frontend_app.st,
        "secrets",
        {
            "COHERE_API_KEY": "secret-cohere-key",
            "WHISPER_MODEL": "tiny",
        },
        raising=False,
    )

    settings = frontend_app.build_runtime_settings()
    assert settings.cohere_api_key == "secret-cohere-key"
    assert settings.whisper_model == "tiny"
    assert settings.has_valid_cohere_key is True


def test_standalone_mode_runs_all_three_modules_without_fastapi(monkeypatch):
    fake_passage = PassageResponse(
        title="Daily Practice",
        content="Practice makes speech clearer every day.",
        word_count=6,
        difficulty="Beginner",
        topic="General",
        length="Short",
        vocabulary_complexity="Simple",
    )
    fake_feedback = FeedbackResponse(
        overall_summary="Great accuracy.",
        mistake_explanations=["No word mistakes detected."],
        areas_for_improvement=["Maintain steady pacing."],
        pronunciation_and_fluency_tips=["Breathe between sentences."],
        recommended_exercises=["Read one short paragraph daily."],
    )

    monkeypatch.setattr(frontend_app, "generate_passage", lambda req, settings=None: fake_passage)
    monkeypatch.setattr(frontend_app, "generate_feedback", lambda req, settings=None: fake_feedback)
    monkeypatch.setattr(frontend_app, "get_cached_whisper_model", lambda name: _FakeWhisperModel())

    settings = Settings(cohere_api_key="secret-cohere-key", whisper_model="tiny")

    passage = frontend_app.run_passage_generation(
        {
            "difficulty": "Beginner",
            "topic": "General",
            "length": "Short",
            "vocabulary_complexity": "Simple",
        },
        settings=settings,
        use_backend=False,
    )
    assert passage["title"] == "Daily Practice"

    evaluation = frontend_app.run_speech_evaluation(
        file_name="recording.wav",
        audio_bytes=_sample_wav_bytes(),
        original_passage=passage["content"],
        settings=settings,
        use_backend=False,
    )
    assert evaluation["accuracy_percent"] == 100.0

    feedback = frontend_app.run_feedback_generation(
        difficulty="Beginner",
        evaluation=evaluation,
        settings=settings,
        use_backend=False,
    )
    assert feedback["overall_summary"] == "Great accuracy."
