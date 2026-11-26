"""FastAPI central backend for SpeakMate AI."""

from contextlib import asynccontextmanager
import os
from typing import Any

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile

from backend.config import get_settings
from backend.llm_client import LLMConfigError, LLMServiceError
from backend.modules.feedback_generator import generate_feedback
from backend.modules.passage_generator import generate_passage
from backend.modules.speech_evaluator import (
    InvalidAudioError,
    TranscriptionError,
    evaluate_speech,
    load_whisper_model,
)
from backend.schemas import (
    EvaluationReport,
    FeedbackRequest,
    FeedbackResponse,
    PassageRequest,
    PassageResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Preload Whisper model once on server startup unless skipped for testing."""
    settings = get_settings()
    skip_preload = os.getenv("SPEAKMATE_SKIP_WHISPER_PRELOAD") == "1"
    if getattr(app.state, "whisper_model", None) is None and not skip_preload:
        app.state.whisper_model = load_whisper_model(settings.whisper_model)
    yield


app = FastAPI(
    title="SpeakMate AI API",
    description="Backend API for AI English passage generation, speech evaluation, and coaching feedback.",
    version="1.0.0",
    lifespan=lifespan,
)


def get_whisper_model(request: Request) -> Any:
    """Return the loaded Whisper model from app state, loading lazily if needed."""
    model = getattr(request.app.state, "whisper_model", None)
    if model is None:
        settings = get_settings()
        model = load_whisper_model(settings.whisper_model)
        request.app.state.whisper_model = model
    return model


@app.get("/health")
def health_check(request: Request) -> dict[str, Any]:
    """Return service health and configuration status."""
    settings = get_settings()
    return {
        "status": "ok",
        "cohere_configured": settings.has_valid_cohere_key,
        "cohere_model": settings.cohere_model,
        "whisper_model": settings.whisper_model,
        "whisper_loaded": getattr(request.app.state, "whisper_model", None) is not None,
    }


@app.post("/api/passage/generate", response_model=PassageResponse)
def create_passage(payload: PassageRequest) -> PassageResponse:
    """Module 1: Generate a personalized English reading passage."""
    try:
        return generate_passage(payload, settings=get_settings())
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/speech/evaluate", response_model=EvaluationReport)
async def evaluate_reading(
    audio: UploadFile = File(...),
    original_passage: str = Form(...),
    whisper_model: Any = Depends(get_whisper_model),
) -> EvaluationReport:
    """Module 2: Transcribe recorded speech and compute accuracy and audio metrics."""
    try:
        audio_bytes = await audio.read()
        return evaluate_speech(
            audio_bytes=audio_bytes,
            original_passage=original_passage,
            whisper_model=whisper_model,
        )
    except InvalidAudioError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except TranscriptionError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/api/feedback/generate", response_model=FeedbackResponse)
def create_feedback(payload: FeedbackRequest) -> FeedbackResponse:
    """Module 3: Generate personalized coaching feedback from an evaluation report."""
    try:
        return generate_feedback(payload, settings=get_settings())
    except LLMConfigError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMServiceError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
