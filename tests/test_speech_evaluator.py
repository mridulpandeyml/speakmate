"""Unit tests for Module 2 speech evaluation and audio processing."""

import io
import numpy as np
import pytest
import soundfile as sf

from backend.modules.speech_evaluator import (
    InvalidAudioError,
    compare_passages,
    evaluate_speech,
    extract_audio_metrics,
    load_audio_from_bytes,
    normalize_words,
)


def _make_wav_bytes(
    signal: np.ndarray,
    sr: int = 16000,
) -> bytes:
    """Serialize a NumPy signal into in-memory WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, signal, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _make_voiced_with_pause(sr: int = 16000) -> np.ndarray:
    """Create a 2.5s synthetic speech-like signal containing two voiced segments and a 0.6s pause."""
    t1 = np.linspace(0, 0.9, int(sr * 0.9), endpoint=False)
    seg1 = 0.25 * np.sin(2 * np.pi * 150.0 * t1) + 0.1 * np.sin(2 * np.pi * 300.0 * t1)
    pause = np.zeros(int(sr * 0.6), dtype=np.float32)
    t2 = np.linspace(0, 1.0, int(sr * 1.0), endpoint=False)
    seg2 = 0.2 * np.sin(2 * np.pi * 185.0 * t2) + 0.1 * np.sin(2 * np.pi * 370.0 * t2)
    return np.concatenate([seg1, pause, seg2]).astype(np.float32)


class _FakeWhisperModel:
    """Minimal Whisper stub returning a fixed transcript."""

    def __init__(self, text: str) -> None:
        self._text = text

    def transcribe(self, audio: np.ndarray, language: str = "en", fp16: bool = False) -> dict:
        assert audio.dtype == np.float32
        assert language == "en"
        assert fp16 is False
        return {"text": self._text}


def test_normalize_words_preserves_contractions():
    assert normalize_words("Don't stop! It's 100% ready.") == ["don't", "stop", "it's", "100", "ready"]


def test_compare_passages_exact_match():
    accuracy, missing, repeated, substituted = compare_passages(
        "The quick brown fox jumps.",
        "the quick brown fox jumps",
    )
    assert accuracy == 100.0
    assert missing == []
    assert repeated == []
    assert substituted == []


def test_compare_passages_detects_missing_repeated_and_substituted():
    accuracy, missing, repeated, substituted = compare_passages(
        "The quick brown fox jumps over the lazy dog",
        "The the fast fox jumps over lazy cat",
    )
    assert accuracy < 100.0
    assert "brown" in missing
    assert "the" in repeated
    assert any(s.expected == "quick" and s.spoken == "fast" for s in substituted)
    assert any(s.expected == "dog" and s.spoken == "cat" for s in substituted)


def test_load_audio_from_bytes_rejects_invalid_inputs():
    with pytest.raises(InvalidAudioError, match="empty"):
        load_audio_from_bytes(b"")

    with pytest.raises(InvalidAudioError, match="Unable to decode"):
        load_audio_from_bytes(b"not a wav file")

    short_wav = _make_wav_bytes(np.ones(1600, dtype=np.float32) * 0.1, sr=16000)  # 0.1s
    with pytest.raises(InvalidAudioError, match="too short"):
        load_audio_from_bytes(short_wav)

    silent_wav = _make_wav_bytes(np.zeros(16000, dtype=np.float32), sr=16000)
    with pytest.raises(InvalidAudioError, match="silent"):
        load_audio_from_bytes(silent_wav)


def test_load_audio_from_bytes_resamples_stereo():
    t = np.linspace(0, 1.0, 44100, endpoint=False)
    mono = (0.3 * np.sin(2 * np.pi * 160.0 * t)).astype(np.float32)
    stereo = np.column_stack([mono, mono])
    wav_bytes = _make_wav_bytes(stereo, sr=44100)

    audio_16k, sr = load_audio_from_bytes(wav_bytes)
    assert sr == 16000
    assert audio_16k.ndim == 1
    assert abs(len(audio_16k) - 16000) <= 2


def test_extract_audio_metrics_measures_pauses_pitch_and_energy():
    signal = _make_voiced_with_pause(sr=16000)
    metrics = extract_audio_metrics(signal, sr=16000, spoken_word_count=5)

    assert metrics.duration_seconds == pytest.approx(2.5, abs=0.05)
    assert metrics.words_per_minute == pytest.approx(120.0, abs=2.0)
    assert metrics.pause_count == 1
    assert metrics.long_pause_count == 0
    assert 130.0 <= metrics.mean_pitch_hz <= 210.0
    assert metrics.pitch_std_hz > 0.0
    assert metrics.mean_energy_rms > 0.0


def test_evaluate_speech_pipeline_with_stub_whisper():
    wav_bytes = _make_wav_bytes(_make_voiced_with_pause(sr=16000), sr=16000)
    stub_model = _FakeWhisperModel("Hello world this is a test")

    report = evaluate_speech(
        audio_bytes=wav_bytes,
        original_passage="Hello world, this is a test.",
        whisper_model=stub_model,
    )

    assert report.accuracy_percent == 100.0
    assert report.expected_word_count == 6
    assert report.spoken_word_count == 6
    assert report.audio_metrics.pause_count == 1
