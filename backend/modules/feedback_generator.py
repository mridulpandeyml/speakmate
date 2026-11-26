"""Module 3: AI-powered personalized coaching feedback using Cohere."""

from backend.config import Settings
from backend.llm_client import generate_structured_response
from backend.schemas import FeedbackRequest, FeedbackResponse

COACHING_TONE_BY_LEVEL: dict[str, str] = {
    "Beginner": (
        "Use warm, encouraging, plain English. Focus on confidence, basic word clarity, "
        "and 2–3 simple, approachable practice steps."
    ),
    "Intermediate": (
        "Provide balanced, constructive coaching. Explain pronunciation/word-recognition mistakes, "
        "address pacing and pause control, and suggest practical fluency drills."
    ),
    "Advanced": (
        "Provide precise, high-standard coaching focused on subtle pronunciation slips, "
        "natural phrasing, prosody (pitch/energy variation), and near-native cadence."
    ),
}


def generate_feedback(
    request: FeedbackRequest,
    settings: Settings | None = None,
) -> FeedbackResponse:
    """Generate personalized speaking feedback from a speech evaluation report."""
    ev = request.evaluation
    m = ev.audio_metrics
    tone_instruction = COACHING_TONE_BY_LEVEL[request.difficulty]

    substitutions_text = (
        ", ".join(f"'{item.expected}' -> '{item.spoken}'" for item in ev.substituted_words[:20])
        or "None"
    )
    missing_text = ", ".join(ev.missing_words[:20]) or "None"
    repeated_text = ", ".join(ev.repeated_words[:20]) or "None"

    system_prompt = (
        "You are SpeakMate AI, an expert English speaking and pronunciation coach. "
        f"Adapt your coaching style to a {request.difficulty} learner: {tone_instruction} "
        "Base every observation strictly on the provided passage, transcription, and acoustic metrics."
    )

    user_prompt = (
        f"Learner Difficulty Level: {request.difficulty}\n\n"
        f"Original Passage:\n{ev.original_passage}\n\n"
        f"Spoken Transcription:\n{ev.transcription or '[No speech detected]'}\n\n"
        "Evaluation Metrics:\n"
        f"- Reading Accuracy: {ev.accuracy_percent}% ({ev.spoken_word_count} spoken / {ev.expected_word_count} expected words)\n"
        f"- Missing Words: {missing_text}\n"
        f"- Repeated Words: {repeated_text}\n"
        f"- Substituted Words (expected -> spoken): {substitutions_text}\n"
        f"- Speaking Speed: {m.words_per_minute} WPM overall ({m.articulation_wpm} WPM articulation rate)\n"
        f"- Pauses: {m.pause_count} pauses >= 0.4s ({m.long_pause_count} long hesitations >= 1.0s), "
        f"total pause time {m.total_pause_seconds}s over {m.duration_seconds}s\n"
        f"- Pitch Variation: mean {m.mean_pitch_hz} Hz, std {m.pitch_std_hz} Hz, range {m.pitch_range_hz} Hz\n"
        f"- Voice Energy (RMS): mean {m.mean_energy_rms}, std {m.energy_std_rms}\n\n"
        "Generate structured coaching feedback that:\n"
        "1. Summarizes overall reading performance.\n"
        "2. Explains the identified mistakes (missing, repeated, substituted words).\n"
        "3. Highlights key areas that need improvement.\n"
        "4. Provides practical pronunciation and fluency suggestions.\n"
        "5. Recommends specific, actionable exercises tailored to weaker areas."
    )

    return generate_structured_response(
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        response_schema=FeedbackResponse,
        temperature=0.5,
        settings=settings,
    )
