"""FastAPI integration tests with mocked Cohere LLM and Whisper dependencies."""

import io
import os
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

os.environ["SPEAKMATE_SKIP_WHISPER_PRELOAD"] = "1"

from backend.config import Settings  # noqa: E402
from backend.llm_client import generate_structured_response  # noqa: E402
from backend.main import app  # noqa: E402
from backend.schemas import FeedbackResponse, PassageResponse  # noqa: E402


class _FakeWhisperModel:
    def transcribe(self, audio: np.ndarray, language: str = "en", fp16: bool = False) -> dict:
        return {"text": "Learning English takes daily practice and patience."}


def _sample_wav_bytes() -> bytes:
    sr = 16000
    t = np.linspace(0, 1.2, int(sr * 1.2), endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 160.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, tone, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def test_health_endpoint():
    with TestClient(app) as client:
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "cohere_configured" in body
    assert body["cohere_model"] == "command-a-03-2025"


def test_cohere_client_parses_structured_json(monkeypatch):
    class _FakeResponse:
        text = '```json\n{"overall_summary": "Great job!", "mistake_explanations": [], "areas_for_improvement": ["Pace"], "pronunciation_and_fluency_tips": ["Pause at commas"], "recommended_exercises": ["Shadowing"]}\n```'

    class _FakeCohereClient:
        def __init__(self, api_key: str) -> None:
            assert api_key == "test-key"

        def chat(self, **kwargs):
            assert kwargs["model"] == "command-a-03-2025"
            assert kwargs["response_format"]["type"] == "json_object"
            return _FakeResponse()

    monkeypatch.setattr("backend.llm_client.cohere.Client", _FakeCohereClient)
    result = generate_structured_response(
        system_prompt="Coach",
        user_prompt="Evaluate",
        response_schema=FeedbackResponse,
        settings=Settings(cohere_api_key="test-key", cohere_model="command-a-03-2025"),
    )
    assert result.overall_summary == "Great job!"
    assert result.areas_for_improvement == ["Pace"]


def test_passage_validation_error_for_custom_without_word_count():
    with TestClient(app) as client:
        resp = client.post(
            "/api/passage/generate",
            json={
                "difficulty": "Beginner",
                "topic": "Travel",
                "length": "Custom",
                "vocabulary_complexity": "Simple",
            },
        )
    assert resp.status_code == 422


def test_passage_generate_success(monkeypatch):
    fake_passage = PassageResponse(
        title="Morning Coffee",
        content="Fresh coffee wakes up the quiet street every morning.",
        word_count=9,
        difficulty="Beginner",
        topic="Daily Life",
        length="Short",
        vocabulary_complexity="Simple",
    )

    monkeypatch.setattr("backend.main.generate_passage", lambda payload, settings=None: fake_passage)

    with TestClient(app) as client:
        resp = client.post(
            "/api/passage/generate",
            json={
                "difficulty": "Beginner",
                "topic": "Daily Life",
                "length": "Short",
                "vocabulary_complexity": "Simple",
            },
        )
    assert resp.status_code == 200
    assert resp.json()["title"] == "Morning Coffee"


def test_passage_generate_returns_503_when_api_key_not_configured(monkeypatch):
    monkeypatch.setenv("COHERE_API_KEY", "your_cohere_api_key_here")
    with TestClient(app) as client:
        resp = client.post(
            "/api/passage/generate",
            json={
                "difficulty": "Beginner",
                "topic": "Daily Life",
                "length": "Short",
                "vocabulary_complexity": "Simple",
            },
        )
    assert resp.status_code == 503
    assert "COHERE_API_KEY" in resp.json()["detail"]


def test_speech_evaluate_endpoint_success_and_invalid_audio():
    app.state.whisper_model = _FakeWhisperModel()
    try:
        with TestClient(app) as client:
            ok_resp = client.post(
                "/api/speech/evaluate",
                files={"audio": ("recording.wav", _sample_wav_bytes(), "audio/wav")},
                data={"original_passage": "Learning English takes daily practice and patience."},
            )
            assert ok_resp.status_code == 200
            data = ok_resp.json()
            assert data["accuracy_percent"] == 100.0
            assert data["audio_metrics"]["words_per_minute"] > 0

            bad_resp = client.post(
                "/api/speech/evaluate",
                files={"audio": ("bad.wav", b"corrupt", "audio/wav")},
                data={"original_passage": "Hello world."},
            )
            assert bad_resp.status_code == 400
    finally:
        app.state.whisper_model = None


def test_feedback_generate_endpoint_success(monkeypatch):
    fake_feedback = FeedbackResponse(
        overall_summary="Clear and steady reading.",
        mistake_explanations=["No major word errors detected."],
        areas_for_improvement=["Vary pitch slightly more at sentence endings."],
        pronunciation_and_fluency_tips=["Pause briefly at punctuation marks."],
        recommended_exercises=["Practice shadowing a 1-minute podcast clip."],
    )
    monkeypatch.setattr("backend.main.generate_feedback", lambda payload, settings=None: fake_feedback)

    app.state.whisper_model = _FakeWhisperModel()
    try:
        with TestClient(app) as client:
            eval_resp = client.post(
                "/api/speech/evaluate",
                files={"audio": ("recording.wav", _sample_wav_bytes(), "audio/wav")},
                data={"original_passage": "Learning English takes daily practice and patience."},
            )
            evaluation = eval_resp.json()

            fb_resp = client.post(
                "/api/feedback/generate",
                json={"difficulty": "Intermediate", "evaluation": evaluation},
            )
            assert fb_resp.status_code == 200
            assert fb_resp.json()["overall_summary"] == "Clear and steady reading."
    finally:
        app.state.whisper_model = None
