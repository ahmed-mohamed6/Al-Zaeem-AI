"""Local Speech-to-Text engine powered by `faster-whisper` (100% free & offline)."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

from al_zaeem_ai.config import DEFAULT_WHISPER_ARABIC_PROMPT, Settings

WHISPER_TARGET_SAMPLE_RATE = 16000


class STTError(RuntimeError):
    """Raised when local speech-to-text initialization or transcription fails."""


@dataclass(frozen=True)
class TranscriptionResult:
    """Result returned by a speech-to-text backend."""

    text: str
    language: str | None = None
    language_probability: float | None = None
    duration_seconds: float | None = None


class SpeechTranscriber(Protocol):
    """Protocol implemented by STT backends (`FasterWhisperSTT` or test doubles)."""

    def transcribe(
        self,
        audio: np.ndarray | bytes | Path,
        *,
        sample_rate: int = WHISPER_TARGET_SAMPLE_RATE,
        language: str | None = None,
    ) -> TranscriptionResult: ...


def _resample_audio(data: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Anti-aliased resampling to `target_sr` via PyAV `libswresample` (with fallback)."""
    if orig_sr == target_sr or orig_sr <= 0 or target_sr <= 0 or data.size == 0:
        return data.astype(np.float32, copy=False)

    try:
        import av

        contiguous = np.ascontiguousarray(data, dtype=np.float32).reshape(1, -1)
        frame = av.AudioFrame.from_ndarray(contiguous, format="flt", layout="mono")
        frame.sample_rate = int(orig_sr)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=int(target_sr))
        out_frames = list(resampler.resample(frame))
        flushed = resampler.resample(None)
        if flushed:
            out_frames.extend(flushed)
        if out_frames:
            return np.concatenate(
                [f.to_ndarray().reshape(-1) for f in out_frames]
            ).astype(np.float32, copy=False)
    except Exception:  # noqa: BLE001
        pass

    duration = len(data) / float(orig_sr)
    target_len = max(1, int(round(duration * target_sr)))
    old_idx = np.linspace(0.0, len(data) - 1, num=len(data), dtype=np.float64)
    new_idx = np.linspace(0.0, len(data) - 1, num=target_len, dtype=np.float64)
    return np.interp(new_idx, old_idx, data).astype(np.float32)


def _decode_with_pyav_16k(audio: bytes | Path) -> tuple[np.ndarray, float]:
    """Decode compressed browser/container audio (WebM/Opus, MP4, OGG, MP3) via PyAV."""
    try:
        import av

        source: Any = str(audio) if isinstance(audio, Path) else io.BytesIO(audio)
        chunks: list[np.ndarray] = []
        with av.open(source) as container:
            audio_streams = [s for s in container.streams if s.type == "audio"]
            if not audio_streams:
                raise STTError("Audio input does not contain an audio stream.")
            resampler = av.AudioResampler(
                format="flt",
                layout="mono",
                rate=WHISPER_TARGET_SAMPLE_RATE,
            )
            for frame in container.decode(audio_streams[0]):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray().reshape(-1)
                    if arr.size:
                        chunks.append(arr.astype(np.float32, copy=False))
            flushed = resampler.resample(None)
            if flushed:
                for out_frame in flushed:
                    arr = out_frame.to_ndarray().reshape(-1)
                    if arr.size:
                        chunks.append(arr.astype(np.float32, copy=False))
    except STTError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise STTError(f"Failed to decode audio input: {exc}") from exc

    if not chunks:
        raise STTError("Decoded audio contains no samples.")

    samples = np.concatenate(chunks).astype(np.float32, copy=False)
    return samples, len(samples) / float(WHISPER_TARGET_SAMPLE_RATE)


def _to_mono_float32_16k(
    audio: np.ndarray | bytes | Path,
    sample_rate: int = WHISPER_TARGET_SAMPLE_RATE,
) -> tuple[np.ndarray, float]:
    """Convert raw samples, encoded audio bytes, or a file path to 16 kHz mono float32."""
    if isinstance(audio, Path):
        try:
            data, sr = sf.read(str(audio), dtype="float32")
        except Exception:  # noqa: BLE001
            return _decode_with_pyav_16k(audio)
    elif isinstance(audio, (bytes, bytearray)):
        if not audio:
            raise STTError("Cannot transcribe empty audio bytes.")
        try:
            data, sr = sf.read(io.BytesIO(audio), dtype="float32")
        except Exception:  # noqa: BLE001
            return _decode_with_pyav_16k(bytes(audio))
    else:
        data = np.asarray(audio, dtype=np.float32)
        sr = sample_rate

    if data.size == 0:
        raise STTError("Cannot transcribe empty audio waveform.")

    # Downmix multi-channel audio to mono
    if data.ndim > 1:
        data = data.mean(axis=1, dtype=np.float32)
    else:
        data = data.astype(np.float32, copy=False)

    # Anti-aliased resampling to 16 kHz if needed
    if sr != WHISPER_TARGET_SAMPLE_RATE and sr > 0:
        data = _resample_audio(data, sr, WHISPER_TARGET_SAMPLE_RATE)
        sr = WHISPER_TARGET_SAMPLE_RATE

    duration_seconds = len(data) / float(sr) if sr > 0 else 0.0
    return data, duration_seconds


class FasterWhisperSTT:
    """Local `faster-whisper` STT with smart CUDA -> CPU (`int8`) fallback."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._model: WhisperModel | None = None
        self.active_device: str | None = None
        self.active_compute_type: str | None = None

    def _load_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model

        requested_device = self.settings.whisper_device
        requested_compute = self.settings.whisper_compute_type

        candidates: list[tuple[str, str]] = []
        if requested_device == "auto":
            cuda_compute = (
                "int8_float16" if requested_compute == "auto" else requested_compute
            )
            cpu_compute = "int8" if requested_compute == "auto" else requested_compute
            candidates.append(("cuda", cuda_compute))
            candidates.append(("cpu", cpu_compute))
        else:
            compute = requested_compute
            if compute == "auto":
                compute = "int8_float16" if requested_device == "cuda" else "int8"
            candidates.append((requested_device, compute))

        last_error: Exception | None = None
        for device, compute_type in candidates:
            try:
                model = WhisperModel(
                    self.settings.whisper_model,
                    device=device,
                    compute_type=compute_type,
                )
                self._model = model
                self.active_device = device
                self.active_compute_type = compute_type
                return model
            except Exception as exc:  # noqa: BLE001
                last_error = exc
                continue

        raise STTError(
            f"Failed to load faster-whisper model '{self.settings.whisper_model}': {last_error}"
        ) from last_error

    def warmup(self) -> tuple[str, str]:
        """Preload the Whisper model and return `(active_device, active_compute_type)`."""
        self._load_model()
        return (self.active_device or "unknown", self.active_compute_type or "unknown")

    def _resolve_initial_prompt(self, language: str | None) -> str | None:
        """Select a language-appropriate Whisper initial prompt.

        Custom `whisper_initial_prompt` values are always honored. When unset, the
        Egyptian Arabic prompt is applied only for explicit Arabic decoding so
        bilingual (`language=None`) English speech is never biased into Arabic script.
        """
        if self.settings.whisper_initial_prompt:
            return self.settings.whisper_initial_prompt
        if isinstance(language, str) and language.strip().lower().startswith("ar"):
            return DEFAULT_WHISPER_ARABIC_PROMPT
        return None

    def _run_transcribe(
        self,
        model: WhisperModel,
        samples: np.ndarray,
        *,
        language: str | None,
    ) -> TranscriptionResult:
        segments, info = model.transcribe(
            samples,
            language=language,
            beam_size=self.settings.whisper_beam_size,
            vad_filter=self.settings.whisper_vad_filter,
            initial_prompt=self._resolve_initial_prompt(language),
            condition_on_previous_text=False,
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
        return TranscriptionResult(
            text=text,
            language=getattr(info, "language", language),
            language_probability=getattr(info, "language_probability", None),
            duration_seconds=getattr(info, "duration", None),
        )

    def transcribe(
        self,
        audio: np.ndarray | bytes | Path,
        *,
        sample_rate: int = WHISPER_TARGET_SAMPLE_RATE,
        language: str | None = None,
    ) -> TranscriptionResult:
        """Transcribe spoken audio to text using local `faster-whisper`."""
        samples, duration = _to_mono_float32_16k(audio, sample_rate=sample_rate)

        target_lang = language if language is not None else self.settings.whisper_language
        if isinstance(target_lang, str) and target_lang.strip().lower() in {"", "auto"}:
            target_lang = None

        model = self._load_model()
        try:
            result = self._run_transcribe(model, samples, language=target_lang)
        except Exception as exc:  # noqa: BLE001
            # On some Linux setups, CUDA loads the model but fails during first
            # inference if cuDNN/cuBLAS runtime libs are missing — seamlessly fall
            # back to CPU int8 when device=='auto'.
            if (
                self.settings.whisper_device == "auto"
                and self.active_device == "cuda"
            ):
                try:
                    cpu_compute = (
                        "int8"
                        if self.settings.whisper_compute_type == "auto"
                        else self.settings.whisper_compute_type
                    )
                    self._model = WhisperModel(
                        self.settings.whisper_model,
                        device="cpu",
                        compute_type=cpu_compute,
                    )
                    self.active_device = "cpu"
                    self.active_compute_type = cpu_compute
                    result = self._run_transcribe(
                        self._model, samples, language=target_lang
                    )
                except Exception as cpu_exc:  # noqa: BLE001
                    raise STTError(
                        f"faster-whisper transcription failed on CUDA ({exc}) "
                        f"and CPU fallback ({cpu_exc})."
                    ) from cpu_exc
            else:
                raise STTError(f"faster-whisper transcription failed: {exc}") from exc

        return TranscriptionResult(
            text=result.text,
            language=result.language,
            language_probability=result.language_probability,
            duration_seconds=result.duration_seconds or duration,
        )
