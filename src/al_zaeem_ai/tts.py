"""Fish Audio Text-to-Speech client using `fish-audio-sdk` (`s3-pro-free`).

Supports both batch `synthesize()` and ultra-low-latency PCM streaming via
`stream_pcm()` (HTTP streaming) and `stream_websocket_pcm()` (real-time WebSocket
piping LLM token deltas directly into Fish Audio).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import Literal, Protocol

from fishaudio import FishAudio, FishAudioError, TTSConfig

from al_zaeem_ai.audio import AudioPlaybackError, get_audio_duration
from al_zaeem_ai.config import Settings

AudioFormat = Literal["mp3", "wav", "pcm", "opus"]


class FishTTSError(RuntimeError):
    """Raised when Fish Audio TTS synthesis fails or is misconfigured."""


@dataclass(frozen=True)
class TTSResult:
    """Synthesized speech artifact returned by a TTS backend."""

    audio_bytes: bytes
    audio_format: AudioFormat
    model: str
    reference_id: str | None
    duration_seconds: float | None = None


class TTSSynthesizer(Protocol):
    """Protocol implemented by TTS engines (FishAudioTTS or test doubles)."""

    def synthesize(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        audio_format: AudioFormat | None = None,
        speed: float | None = None,
    ) -> TTSResult: ...


class FishAudioTTS:
    """Wrapper around Fish Audio's `s3-pro-free` TTS API (batch + real-time streaming)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        api_key = (
            settings.fish_api_key.get_secret_value().strip()
            if settings.fish_api_key
            else ""
        )
        if not api_key:
            raise FishTTSError(
                "FISH_API_KEY is not set. Add your Fish Audio API key to .env."
            )
        self._client = FishAudio(api_key=api_key)

    def synthesize(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        audio_format: AudioFormat | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        """Convert tagged spoken text into full audio bytes via Fish Audio."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise FishTTSError("Cannot synthesize empty text.")

        target_model = model or self.settings.fish_tts_model
        target_ref = (
            reference_id if reference_id is not None else self.settings.fish_reference_id
        )
        target_format: AudioFormat = audio_format or self.settings.fish_audio_format
        target_speed = speed if speed is not None else self.settings.fish_tts_speed

        config = TTSConfig(
            format=target_format,
            normalize=self.settings.fish_tts_normalize,
            latency=self.settings.fish_tts_latency,
        )

        try:
            audio_bytes = self._client.tts.convert(
                text=cleaned_text,
                reference_id=target_ref,
                model=target_model,
                format=target_format,
                latency=self.settings.fish_tts_latency,
                speed=target_speed if target_speed != 1.0 else None,
                config=config,
            )
        except FishAudioError as exc:
            raise FishTTSError(f"Fish Audio API error: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise FishTTSError(f"Unexpected Fish Audio TTS error: {exc}") from exc

        if not audio_bytes:
            raise FishTTSError("Fish Audio returned empty audio data.")

        duration: float | None = None
        if target_format in {"wav", "mp3"}:
            try:
                duration = get_audio_duration(audio_bytes)
            except AudioPlaybackError:
                duration = None

        return TTSResult(
            audio_bytes=audio_bytes,
            audio_format=target_format,
            model=target_model,
            reference_id=target_ref,
            duration_seconds=duration,
        )

    def stream_pcm(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        """Stream signed 16-bit mono PCM chunks over HTTP for ~0.3s TTFA."""
        cleaned_text = text.strip()
        if not cleaned_text:
            raise FishTTSError("Cannot synthesize empty text.")

        target_model = model or self.settings.fish_tts_model
        target_ref = (
            reference_id if reference_id is not None else self.settings.fish_reference_id
        )
        target_sr = sample_rate or self.settings.fish_stream_sample_rate
        target_speed = speed if speed is not None else self.settings.fish_tts_speed

        config = TTSConfig(
            format="pcm",
            sample_rate=target_sr,
            normalize=self.settings.fish_tts_normalize,
            latency=self.settings.fish_tts_latency,
            chunk_length=120,
            min_chunk_length=20,
        )

        try:
            for chunk in self._client.tts.stream(
                text=cleaned_text,
                reference_id=target_ref,
                model=target_model,
                format="pcm",
                latency=self.settings.fish_tts_latency,
                speed=target_speed if target_speed != 1.0 else None,
                config=config,
            ):
                if chunk:
                    yield chunk
        except FishAudioError as exc:
            raise FishTTSError(f"Fish Audio streaming API error: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise FishTTSError(f"Unexpected Fish Audio streaming error: {exc}") from exc

    def stream_websocket_pcm(
        self,
        text_chunks: Iterable[str],
        *,
        model: str | None = None,
        reference_id: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        """Pipe live LLM text tokens into Fish Audio WebSocket and yield 16-bit PCM chunks."""
        target_model = model or self.settings.fish_tts_model
        target_ref = (
            reference_id if reference_id is not None else self.settings.fish_reference_id
        )
        target_sr = sample_rate or self.settings.fish_stream_sample_rate
        target_speed = speed if speed is not None else self.settings.fish_tts_speed

        config = TTSConfig(
            format="pcm",
            sample_rate=target_sr,
            normalize=self.settings.fish_tts_normalize,
            latency=self.settings.fish_tts_latency,
            chunk_length=120,
            min_chunk_length=20,
        )

        try:
            for chunk in self._client.tts.stream_websocket(
                text_chunks,
                reference_id=target_ref,
                model=target_model,
                format="pcm",
                latency=self.settings.fish_tts_latency,
                speed=target_speed if target_speed != 1.0 else None,
                config=config,
                auto_flush=True,
            ):
                if chunk:
                    yield chunk
        except FishAudioError as exc:
            raise FishTTSError(f"Fish Audio WebSocket error: {exc}") from exc
        except Exception as exc:  # noqa: BLE001
            raise FishTTSError(f"Unexpected Fish Audio WebSocket error: {exc}") from exc
