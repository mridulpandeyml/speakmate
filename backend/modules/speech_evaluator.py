"""Module 2: Speech transcription (Whisper), accuracy comparison, and Librosa audio metrics."""

import difflib
import io
import re
from typing import Any

import librosa
import numpy as np
import soundfile as sf
import whisper

from backend.schemas import AudioMetrics, EvaluationReport, SubstitutedWord

TARGET_SAMPLE_RATE = 16000
MIN_AUDIO_DURATION_SEC = 0.5
MAX_AUDIO_BYTES = 25 * 1024 * 1024  # 25 MB
SHORT_PAUSE_THRESHOLD_SEC = 0.4
LONG_PAUSE_THRESHOLD_SEC = 1.0


class InvalidAudioError(ValueError):
    """Raised when uploaded audio is empty, unreadable, silent, or too short."""


class TranscriptionError(RuntimeError):
    """Raised when Whisper fails to transcribe the audio."""


def load_whisper_model(model_name: str = "base") -> Any:
    """Load and return an OpenAI Whisper model instance."""
    return whisper.load_model(model_name)


def load_audio_from_bytes(
    audio_bytes: bytes,
    target_sr: int = TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, int]:
    """Decode uploaded audio bytes into a validated mono float32 waveform."""
    if not audio_bytes:
        raise InvalidAudioError("Uploaded audio file is empty.")
    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise InvalidAudioError("Audio file exceeds the 25 MB limit.")

    try:
        audio, orig_sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=False)
    except Exception as exc:
        raise InvalidAudioError(
            "Unable to decode audio file. Please record via the microphone or upload a valid WAV file."
        ) from exc

    if audio.size == 0 or orig_sr <= 0:
        raise InvalidAudioError("Audio stream contains no samples.")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1, dtype=np.float32)

    if not np.all(np.isfinite(audio)):
        raise InvalidAudioError("Audio file contains invalid non-finite samples.")

    duration = len(audio) / float(orig_sr)
    if duration < MIN_AUDIO_DURATION_SEC:
        raise InvalidAudioError(
            f"Recording is too short ({duration:.2f}s). Please record at least {MIN_AUDIO_DURATION_SEC}s of speech."
        )

    if float(np.max(np.abs(audio))) < 1e-5:
        raise InvalidAudioError(
            "Recording appears completely silent. Please check your microphone and try again."
        )

    if orig_sr != target_sr:
        audio = librosa.resample(audio, orig_sr=orig_sr, target_sr=target_sr)

    audio = np.ascontiguousarray(audio, dtype=np.float32)
    return audio, target_sr


def transcribe_audio(audio_16k: np.ndarray, whisper_model: Any) -> str:
    """Transcribe a 16 kHz mono float32 waveform using OpenAI Whisper."""
    try:
        result = whisper_model.transcribe(audio_16k, language="en", fp16=False)
    except Exception as exc:
        raise TranscriptionError(f"Whisper transcription failed: {exc}") from exc

    return str(result.get("text", "")).strip()


def normalize_words(text: str) -> list[str]:
    """Normalize text into lowercase word tokens while preserving contractions."""
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", text.lower())


def compare_passages(
    original_passage: str,
    transcription: str,
) -> tuple[float, list[str], list[str], list[SubstitutedWord]]:
    """Compare expected passage words against spoken transcription words."""
    expected_words = normalize_words(original_passage)
    spoken_words = normalize_words(transcription)

    if not expected_words:
        return 0.0, [], [], []

    matcher = difflib.SequenceMatcher(None, expected_words, spoken_words, autojunk=False)
    matched_count = 0
    missing_words: list[str] = []
    repeated_words: list[str] = []
    substituted_words: list[SubstitutedWord] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            matched_count += i2 - i1
        elif tag == "delete":
            missing_words.extend(expected_words[i1:i2])
        elif tag == "insert":
            for j in range(j1, j2):
                word = spoken_words[j]
                prev_spoken = spoken_words[j - 1] if j > 0 else None
                prev_expected = expected_words[i1 - 1] if i1 > 0 else None
                next_expected = expected_words[i1] if i1 < len(expected_words) else None
                if word in (prev_spoken, prev_expected, next_expected):
                    repeated_words.append(word)
        elif tag == "replace":
            exp_slice = expected_words[i1:i2]
            filtered_spoken: list[str] = []
            for j in range(j1, j2):
                word = spoken_words[j]
                if j > 0 and word == spoken_words[j - 1]:
                    repeated_words.append(word)
                else:
                    filtered_spoken.append(word)

            pair_count = min(len(exp_slice), len(filtered_spoken))
            for k in range(pair_count):
                substituted_words.append(
                    SubstitutedWord(expected=exp_slice[k], spoken=filtered_spoken[k])
                )
            if len(exp_slice) > pair_count:
                missing_words.extend(exp_slice[pair_count:])

    accuracy_percent = round((matched_count / len(expected_words)) * 100.0, 2)
    return accuracy_percent, missing_words, repeated_words, substituted_words


def extract_audio_metrics(
    audio: np.ndarray,
    sr: int,
    spoken_word_count: int,
) -> AudioMetrics:
    """Extract speaking speed, pause patterns, pitch, and energy metrics via Librosa."""
    duration_seconds = float(len(audio) / float(sr))

    # Speech vs. pause segmentation
    intervals = librosa.effects.split(audio, top_db=25, frame_length=2048, hop_length=512)
    speaking_duration_seconds = float(
        sum((end - start) / float(sr) for start, end in intervals)
    )

    # Measure gaps between active speech intervals (ignores leading/trailing silence)
    gaps = [
        (intervals[idx][0] - intervals[idx - 1][1]) / float(sr)
        for idx in range(1, len(intervals))
    ]
    pause_gaps = [g for g in gaps if g >= SHORT_PAUSE_THRESHOLD_SEC]
    long_pauses = [g for g in gaps if g >= LONG_PAUSE_THRESHOLD_SEC]
    total_pause_seconds = float(sum(pause_gaps))

    words_per_minute = (
        round((spoken_word_count / duration_seconds) * 60.0, 1)
        if duration_seconds > 0
        else 0.0
    )
    articulation_wpm = (
        round((spoken_word_count / speaking_duration_seconds) * 60.0, 1)
        if speaking_duration_seconds > 0
        else 0.0
    )
    pause_ratio = (
        round(total_pause_seconds / duration_seconds, 3) if duration_seconds > 0 else 0.0
    )

    # Frame-level RMS energy
    rms = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
    rms_threshold = max(float(np.max(rms)) * 0.1, 1e-5)
    speech_rms = rms[rms >= rms_threshold]
    energy_samples = speech_rms if speech_rms.size > 0 else rms
    mean_energy_rms = round(float(np.mean(energy_samples)), 4)
    energy_std_rms = round(float(np.std(energy_samples)), 4)

    # Pitch estimation (YIN) masked to active speech frames inside typical human voice range
    fmin, fmax = 65.0, 400.0
    f0 = librosa.yin(audio, fmin=fmin, fmax=fmax, sr=sr, frame_length=2048, hop_length=512)
    min_len = min(len(f0), len(rms))
    f0 = f0[:min_len]
    rms_aligned = rms[:min_len]
    voiced_mask = (
        np.isfinite(f0)
        & (f0 > fmin + 1.0)
        & (f0 < fmax - 1.0)
        & (rms_aligned >= rms_threshold)
    )
    voiced_f0 = f0[voiced_mask]

    if voiced_f0.size >= 2:
        mean_pitch_hz = round(float(np.mean(voiced_f0)), 1)
        pitch_std_hz = round(float(np.std(voiced_f0)), 1)
        p95, p5 = np.percentile(voiced_f0, [95, 5])
        pitch_range_hz = round(float(p95 - p5), 1)
    elif voiced_f0.size == 1:
        mean_pitch_hz = round(float(voiced_f0[0]), 1)
        pitch_std_hz = 0.0
        pitch_range_hz = 0.0
    else:
        mean_pitch_hz = 0.0
        pitch_std_hz = 0.0
        pitch_range_hz = 0.0

    return AudioMetrics(
        duration_seconds=round(duration_seconds, 2),
        speaking_duration_seconds=round(speaking_duration_seconds, 2),
        words_per_minute=words_per_minute,
        articulation_wpm=articulation_wpm,
        pause_count=len(pause_gaps),
        long_pause_count=len(long_pauses),
        total_pause_seconds=round(total_pause_seconds, 2),
        pause_ratio=pause_ratio,
        mean_pitch_hz=mean_pitch_hz,
        pitch_std_hz=pitch_std_hz,
        pitch_range_hz=pitch_range_hz,
        mean_energy_rms=mean_energy_rms,
        energy_std_rms=energy_std_rms,
    )


def evaluate_speech(
    audio_bytes: bytes,
    original_passage: str,
    whisper_model: Any,
) -> EvaluationReport:
    """Run the full Module 2 pipeline: decode, transcribe, compare text, and extract metrics."""
    clean_passage = original_passage.strip()
    if not clean_passage:
        raise InvalidAudioError("Original passage cannot be empty.")

    audio_16k, sr = load_audio_from_bytes(audio_bytes, target_sr=TARGET_SAMPLE_RATE)
    transcription = transcribe_audio(audio_16k, whisper_model)

    expected_words = normalize_words(clean_passage)
    spoken_words = normalize_words(transcription)
    accuracy_percent, missing_words, repeated_words, substituted_words = compare_passages(
        clean_passage, transcription
    )
    audio_metrics = extract_audio_metrics(audio_16k, sr, len(spoken_words))

    return EvaluationReport(
        original_passage=clean_passage,
        transcription=transcription,
        expected_word_count=len(expected_words),
        spoken_word_count=len(spoken_words),
        accuracy_percent=accuracy_percent,
        missing_words=missing_words,
        repeated_words=repeated_words,
        substituted_words=substituted_words,
        audio_metrics=audio_metrics,
    )
