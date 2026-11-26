"""Streamlit frontend for SpeakMate AI (supports FastAPI backend or standalone cloud mode)."""

import os
from pathlib import Path
import sys
from typing import Any

from dotenv import load_dotenv
from pydantic import ValidationError
import requests
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(dotenv_path=ROOT_DIR / ".env", override=False)

from backend.config import PLACEHOLDER_API_KEYS, Settings  # noqa: E402
from backend.llm_client import LLMConfigError, LLMServiceError  # noqa: E402
from backend.modules.feedback_generator import generate_feedback  # noqa: E402
from backend.modules.passage_generator import generate_passage  # noqa: E402
from backend.modules.speech_evaluator import (  # noqa: E402
    InvalidAudioError,
    TranscriptionError,
    evaluate_speech,
    load_whisper_model,
)
from backend.schemas import EvaluationReport, FeedbackRequest, PassageRequest  # noqa: E402

SAMPLE_PASSAGE = {
    "title": "The Rhythm of Morning Habits",
    "content": (
        "Every morning offers a quiet chance to reset our focus before the day accelerates. "
        "When people read aloud for just ten minutes, they train both clarity and steady breathing. "
        "Slowing down at commas and emphasizing key verbs helps listeners follow each idea effortlessly."
    ),
    "word_count": 46,
    "difficulty": "Intermediate",
    "topic": "Daily Life",
    "length": "Short",
    "vocabulary_complexity": "Moderate",
}


def get_config_value(key: str, default: str = "") -> str:
    """Read a config value from Streamlit secrets or environment variables."""
    try:
        secret_val = st.secrets.get(key)
        if secret_val is not None:
            secret_str = str(secret_val).strip()
            if secret_str and secret_str not in PLACEHOLDER_API_KEYS:
                return secret_str
    except Exception:
        pass

    env_val = os.getenv(key, "").strip()
    if env_val and env_val not in PLACEHOLDER_API_KEYS:
        return env_val

    return default


def build_runtime_settings() -> Settings:
    """Build runtime Settings from .env, environment variables, or Streamlit secrets."""
    return Settings(
        cohere_api_key=get_config_value("COHERE_API_KEY", ""),
        cohere_model=get_config_value("COHERE_MODEL", "command-a-03-2025"),
        whisper_model=get_config_value("WHISPER_MODEL", "base"),
        api_base_url=get_config_value("API_BASE_URL", "http://127.0.0.1:8000"),
    )


@st.cache_resource(show_spinner="Loading Whisper speech model (first run only)...")
def get_cached_whisper_model(model_name: str) -> Any:
    """Load and cache the Whisper model once per Streamlit server process."""
    return load_whisper_model(model_name)


def init_session_state() -> None:
    """Initialize Streamlit session state keys."""
    defaults: dict[str, Any] = {
        "passage": None,
        "evaluation": None,
        "feedback": None,
        "feedback_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def fetch_backend_health(api_base_url: str) -> dict[str, Any] | None:
    """Query the FastAPI health endpoint if a local/remote backend is running."""
    try:
        resp = requests.get(f"{api_base_url.rstrip('/')}/health", timeout=2)
        if resp.ok:
            return resp.json()
    except requests.RequestException:
        return None
    return None


def extract_error_detail(response: requests.Response) -> str:
    """Extract a readable error message from a FastAPI error response."""
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except ValueError:
        pass
    return response.text or f"HTTP {response.status_code}"


def run_passage_generation(
    payload: dict[str, Any],
    settings: Settings,
    use_backend: bool,
) -> dict[str, Any]:
    """Generate a reading passage via FastAPI or directly in standalone mode."""
    if use_backend:
        resp = requests.post(
            f"{settings.api_base_url.rstrip('/')}/api/passage/generate",
            json=payload,
            timeout=60,
        )
        if not resp.ok:
            raise RuntimeError(extract_error_detail(resp))
        return resp.json()

    req = PassageRequest.model_validate(payload)
    return generate_passage(req, settings=settings).model_dump()


def run_speech_evaluation(
    file_name: str,
    audio_bytes: bytes,
    original_passage: str,
    settings: Settings,
    use_backend: bool,
) -> dict[str, Any]:
    """Evaluate recorded speech via FastAPI or directly in standalone mode."""
    if use_backend:
        resp = requests.post(
            f"{settings.api_base_url.rstrip('/')}/api/speech/evaluate",
            files={"audio": (file_name, audio_bytes, "audio/wav")},
            data={"original_passage": original_passage},
            timeout=180,
        )
        if not resp.ok:
            raise RuntimeError(extract_error_detail(resp))
        return resp.json()

    whisper_model = get_cached_whisper_model(settings.whisper_model)
    report = evaluate_speech(
        audio_bytes=audio_bytes,
        original_passage=original_passage,
        whisper_model=whisper_model,
    )
    return report.model_dump()


def run_feedback_generation(
    difficulty: str,
    evaluation: dict[str, Any],
    settings: Settings,
    use_backend: bool,
) -> dict[str, Any]:
    """Generate AI coaching feedback via FastAPI or directly in standalone mode."""
    if use_backend:
        resp = requests.post(
            f"{settings.api_base_url.rstrip('/')}/api/feedback/generate",
            json={"difficulty": difficulty, "evaluation": evaluation},
            timeout=60,
        )
        if not resp.ok:
            raise RuntimeError(extract_error_detail(resp))
        return resp.json()

    req = FeedbackRequest(
        difficulty=difficulty,  # type: ignore[arg-type]
        evaluation=EvaluationReport.model_validate(evaluation),
    )
    return generate_feedback(req, settings=settings).model_dump()


def main() -> None:
    """Render the SpeakMate AI Streamlit application."""
    st.set_page_config(
        page_title="SpeakMate AI – English Speaking Coach",
        page_icon="🎙️",
        layout="wide",
    )
    init_session_state()

    settings = build_runtime_settings()
    health = fetch_backend_health(settings.api_base_url)
    use_backend = health is not None

    st.title("🎙️ SpeakMate AI – English Speaking Coach")
    st.caption(
        "Generate personalized reading passages, record your voice, and get speech metrics plus AI coaching."
    )

    with st.sidebar:
        st.header("Runtime Status")
        if health:
            st.success("FastAPI backend connected")
            llm_ok = bool(health.get("cohere_configured"))
            cohere_model = health.get("cohere_model", settings.cohere_model)
            whisper_name = health.get("whisper_model", settings.whisper_model)
        else:
            st.info("Standalone mode (built-in engine)")
            llm_ok = settings.has_valid_cohere_key
            cohere_model = settings.cohere_model
            whisper_name = settings.whisper_model

        if llm_ok:
            st.caption(f"Cohere: ready (`{cohere_model}`)")
        else:
            st.warning("Set `COHERE_API_KEY` in `.env` or Streamlit Secrets.")
        st.caption(f"Whisper model: `{whisper_name}`")

        st.divider()
        st.header("1. Passage Preferences")

        difficulty = st.selectbox(
            "Difficulty Level",
            options=["Beginner", "Intermediate", "Advanced"],
            index=1,
        )

        topic_choice = st.selectbox(
            "Topic",
            options=[
                "General",
                "Technology",
                "Education",
                "Science",
                "Daily Life",
                "Business",
                "Travel",
                "Custom...",
            ],
        )
        custom_topic = ""
        if topic_choice == "Custom...":
            custom_topic = st.text_input("Enter custom topic", placeholder="e.g., Space exploration")
        topic = custom_topic.strip() if topic_choice == "Custom..." and custom_topic.strip() else topic_choice

        length_option = st.selectbox(
            "Passage Length",
            options=["Short", "Medium", "Long", "Custom"],
            index=1,
        )
        custom_word_count = None
        if length_option == "Custom":
            custom_word_count = int(
                st.number_input("Target Word Count", min_value=30, max_value=600, value=120, step=10)
            )

        vocabulary_complexity = st.selectbox(
            "Vocabulary Complexity",
            options=["Simple", "Moderate", "Advanced"],
            index=1,
        )

        if st.button("✨ Generate Passage", type="primary", use_container_width=True):
            payload: dict[str, Any] = {
                "difficulty": difficulty,
                "topic": topic,
                "length": length_option,
                "vocabulary_complexity": vocabulary_complexity,
            }
            if custom_word_count is not None:
                payload["custom_word_count"] = custom_word_count

            with st.spinner("Generating personalized passage with Cohere..."):
                try:
                    st.session_state["passage"] = run_passage_generation(
                        payload=payload,
                        settings=settings,
                        use_backend=use_backend,
                    )
                    st.session_state["evaluation"] = None
                    st.session_state["feedback"] = None
                    st.session_state["feedback_error"] = None
                except (
                    LLMConfigError,
                    LLMServiceError,
                    ValidationError,
                    requests.RequestException,
                    RuntimeError,
                ) as exc:
                    st.error(str(exc))

        if st.button("Use Sample Passage (Offline)", use_container_width=True):
            st.session_state["passage"] = SAMPLE_PASSAGE
            st.session_state["evaluation"] = None
            st.session_state["feedback"] = None
            st.session_state["feedback_error"] = None

    passage = st.session_state.get("passage")
    if not passage:
        st.info(
            "Select your preferences in the sidebar and click **Generate Passage** "
            "(or **Use Sample Passage (Offline)** to test microphone recording immediately)."
        )
        st.stop()

    st.subheader(f"📖 {passage['title']}")
    meta_cols = st.columns(4)
    meta_cols[0].caption(f"**Difficulty:** {passage['difficulty']}")
    meta_cols[1].caption(f"**Topic:** {passage['topic']}")
    meta_cols[2].caption(f"**Vocabulary:** {passage['vocabulary_complexity']}")
    meta_cols[3].caption(f"**Words:** {passage['word_count']}")

    st.markdown(
        f"""
        <div style="padding: 1.2rem; border-radius: 0.6rem; border: 1px solid rgba(128,128,128,0.3); font-size: 1.08rem; line-height: 1.7;">
            {passage['content']}
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.divider()

    st.subheader("🎤 2. Record Your Reading")
    recorded_audio = st.audio_input("Click the microphone to record yourself reading the passage above")

    with st.expander("Optional: Upload a WAV file instead"):
        uploaded_wav = st.file_uploader("Upload WAV audio", type=["wav"], label_visibility="collapsed")

    audio_file = recorded_audio or uploaded_wav

    if audio_file is not None:
        if st.button("🔍 Evaluate & Get AI Feedback", type="primary"):
            audio_bytes = audio_file.getvalue()
            file_name = getattr(audio_file, "name", None) or "recording.wav"

            with st.spinner("Transcribing with Whisper and analyzing speech metrics..."):
                try:
                    evaluation = run_speech_evaluation(
                        file_name=file_name,
                        audio_bytes=audio_bytes,
                        original_passage=passage["content"],
                        settings=settings,
                        use_backend=use_backend,
                    )
                except (
                    InvalidAudioError,
                    TranscriptionError,
                    requests.RequestException,
                    RuntimeError,
                ) as exc:
                    st.error(f"Evaluation failed: {exc}")
                    st.stop()

            st.session_state["evaluation"] = evaluation
            st.session_state["feedback"] = None
            st.session_state["feedback_error"] = None

            with st.spinner("Generating personalized coaching feedback with Cohere..."):
                try:
                    st.session_state["feedback"] = run_feedback_generation(
                        difficulty=passage["difficulty"],
                        evaluation=evaluation,
                        settings=settings,
                        use_backend=use_backend,
                    )
                except (
                    LLMConfigError,
                    LLMServiceError,
                    ValidationError,
                    requests.RequestException,
                    RuntimeError,
                ) as exc:
                    st.session_state["feedback_error"] = str(exc)

    evaluation = st.session_state.get("evaluation")
    if evaluation:
        st.divider()
        st.subheader("📊 3. Speech Evaluation Report")
        metrics = evaluation["audio_metrics"]

        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Reading Accuracy", f"{evaluation['accuracy_percent']}%")
        k2.metric("Speaking Speed", f"{metrics['words_per_minute']} WPM")
        k3.metric(
            "Pauses (≥0.4s)",
            f"{metrics['pause_count']}",
            delta=f"{metrics['long_pause_count']} long (≥1s)",
            delta_color="off",
        )
        k4.metric(
            "Mean Pitch",
            f"{metrics['mean_pitch_hz']} Hz",
            delta=f"±{metrics['pitch_std_hz']} Hz std",
            delta_color="off",
        )
        k5.metric(
            "Voice Energy (RMS)",
            f"{metrics['mean_energy_rms']:.4f}",
            delta=f"±{metrics['energy_std_rms']:.4f} std",
            delta_color="off",
        )

        col_left, col_right = st.columns(2)
        with col_left:
            st.markdown("**Whisper Transcription**")
            st.info(evaluation["transcription"] or "_No speech detected in transcription._")
            st.caption(
                f"Duration: {metrics['duration_seconds']}s | Active speech: {metrics['speaking_duration_seconds']}s | "
                f"Articulation rate: {metrics['articulation_wpm']} WPM | Pitch range: {metrics['pitch_range_hz']} Hz"
            )

        with col_right:
            st.markdown("**Word-Level Comparison**")
            missing = evaluation["missing_words"]
            repeated = evaluation["repeated_words"]
            substituted = evaluation["substituted_words"]

            st.write(f"- **Missing words ({len(missing)}):** {', '.join(missing) if missing else 'None'}")
            st.write(f"- **Repeated words ({len(repeated)}):** {', '.join(repeated) if repeated else 'None'}")
            if substituted:
                sub_str = ", ".join(f"`{s['expected']}` → `{s['spoken']}`" for s in substituted)
                st.write(f"- **Substituted words ({len(substituted)}):** {sub_str}")
            else:
                st.write("- **Substituted words (0):** None")

    feedback = st.session_state.get("feedback")
    feedback_error = st.session_state.get("feedback_error")

    if feedback_error:
        st.warning(f"AI Feedback unavailable: {feedback_error}")

    if feedback:
        st.divider()
        st.subheader("🧠 4. AI Coaching Feedback")
        st.markdown(f"**Overall Summary**\n\n{feedback['overall_summary']}")

        fb_col1, fb_col2 = st.columns(2)
        with fb_col1:
            st.markdown("**Mistakes Explained**")
            for item in feedback["mistake_explanations"]:
                st.write(f"- {item}")

            st.markdown("**Areas for Improvement**")
            for item in feedback["areas_for_improvement"]:
                st.write(f"- {item}")

        with fb_col2:
            st.markdown("**Pronunciation & Fluency Tips**")
            for item in feedback["pronunciation_and_fluency_tips"]:
                st.write(f"- {item}")

            st.markdown("**Recommended Exercises**")
            for item in feedback["recommended_exercises"]:
                st.write(f"- {item}")


if __name__ == "__main__":
    main()
