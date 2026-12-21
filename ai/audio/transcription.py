"""Speech-to-text for video clips with graceful offline degradation.

Extracts a 16 kHz mono WAV track with FFmpeg and transcribes it with
``faster-whisper`` when that optional dependency is installed. Missing tools,
missing audio tracks, or missing model weights never raise: they return a
non-predictive :class:`AudioTranscriptionResult` that the orchestrator reports
transparently without penalizing fused scores.
"""

from __future__ import annotations

import importlib.util
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path

from shared.contracts.enums import ModuleStatus

_PREDICTIVE_STATUSES = frozenset({ModuleStatus.SUCCESS, ModuleStatus.LOW_CONFIDENCE})
_MIN_TRANSCRIPT_CHARS = 8
_MAX_TRANSCRIPT_CHARS = 4000
_MODEL_CACHE: dict[tuple[str, str], object] = {}


@dataclass(frozen=True, slots=True)
class AudioTranscriptionResult:
    status: ModuleStatus
    text: str | None
    summary: str


def _unavailable(reason: str) -> AudioTranscriptionResult:
    return AudioTranscriptionResult(
        status=ModuleStatus.UNAVAILABLE_MODEL,
        text=None,
        summary=reason,
    )


def _extract_audio_track(video_path: Path, wav_path: Path, timeout_seconds: float) -> str | None:
    """Write a 16 kHz mono WAV; return ``None`` on success or a failure reason."""
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return "ffmpeg is not installed; audio transcription is unavailable."
    try:
        completed = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(wav_path),
            ],
            capture_output=True,
            timeout=max(5.0, timeout_seconds),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return "Audio extraction timed out."
    except OSError:
        return "Audio extraction could not start."
    if completed.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size <= 44:
        return "no_audio_track"
    return None


def _load_whisper(model_size: str, download_root: Path) -> object | None:
    key = (model_size, str(download_root))
    cached = _MODEL_CACHE.get(key)
    if cached is not None:
        return cached
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        return None
    try:
        download_root.mkdir(parents=True, exist_ok=True)
        model = WhisperModel(
            model_size, device="cpu", compute_type="int8", download_root=str(download_root)
        )
    except Exception:
        return None
    _MODEL_CACHE[key] = model
    return model


def transcribe_video_audio(
    video_path: str | Path,
    *,
    enabled: bool = True,
    model_size: str = "base",
    download_root: str | Path = "./model_artifacts/audio/whisper",
    timeout_seconds: float = 60.0,
) -> AudioTranscriptionResult:
    """Transcribe the audio track of ``video_path`` into plain English text."""
    if not enabled:
        return AudioTranscriptionResult(
            status=ModuleStatus.INSUFFICIENT_INPUT,
            text=None,
            summary="Audio transcription is disabled by configuration.",
        )
    path = Path(video_path)
    if not path.is_file():
        return AudioTranscriptionResult(
            status=ModuleStatus.MISSING_RESULTS,
            text=None,
            summary="Video file is unavailable for audio transcription.",
        )

    # Check optional dependency before spawning ffmpeg or creating temp files.
    if importlib.util.find_spec("faster_whisper") is None:
        return _unavailable(
            "faster-whisper is not installed; "
            "run `pip install 'multimodal-misinfo-backend[audio]'`."
        )

    with tempfile.TemporaryDirectory(prefix="sentilliq-audio-") as tmp:
        wav_path = Path(tmp) / "track.wav"
        extract_error = _extract_audio_track(path, wav_path, timeout_seconds)
        if extract_error == "no_audio_track":
            return AudioTranscriptionResult(
                status=ModuleStatus.MISSING_RESULTS,
                text=None,
                summary="Video has no audio track to transcribe.",
            )
        if extract_error is not None:
            return _unavailable(extract_error)

        model = _load_whisper(model_size, Path(download_root))
        if model is None:
            return _unavailable(
                "faster-whisper is not installed; "
                "run `pip install 'multimodal-misinfo-backend[audio]'`."
            )
        try:
            segments, _info = model.transcribe(str(wav_path), language="en", beam_size=1)
            parts: list[str] = []
            total = 0
            for segment in segments:
                piece = (segment.text or "").strip()
                if not piece:
                    continue
                parts.append(piece)
                total += len(piece) + 1
                if total >= _MAX_TRANSCRIPT_CHARS:
                    break
        except Exception:
            return AudioTranscriptionResult(
                status=ModuleStatus.FAILURE,
                text=None,
                summary="Audio transcription failed; continuing without a transcript.",
            )

    transcript = " ".join(parts)[:_MAX_TRANSCRIPT_CHARS].strip()
    if len(transcript) < _MIN_TRANSCRIPT_CHARS:
        return AudioTranscriptionResult(
            status=ModuleStatus.MISSING_RESULTS,
            text=None,
            summary="Audio track produced no usable speech transcript.",
        )
    return AudioTranscriptionResult(
        status=ModuleStatus.SUCCESS,
        text=transcript,
        summary=f"Transcribed {len(transcript)} characters of spoken audio.",
    )


def is_predictive(result: AudioTranscriptionResult) -> bool:
    """Return ``True`` when the transcript may be forwarded to downstream modules."""
    return result.status in _PREDICTIVE_STATUSES and bool(result.text)
