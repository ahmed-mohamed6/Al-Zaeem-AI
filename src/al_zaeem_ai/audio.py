"""Local audio decoding, real-time PCM streaming playback, and saving helpers."""

from __future__ import annotations

import io
import wave
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


class AudioPlaybackError(RuntimeError):
    """Raised when audio decoding or local speaker playback fails."""


def pcm_to_wav(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 24000,
    channels: int = 1,
    sample_width: int = 2,
) -> bytes:
    """Wrap raw signed little-endian PCM bytes in a standard RIFF WAV container."""
    aligned_len = len(pcm_bytes) - (len(pcm_bytes) % (channels * sample_width))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(sample_width)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes[:aligned_len])
    return buf.getvalue()


class PCMStreamPlayer:
    """Real-time speaker player for streamed signed 16-bit mono PCM audio chunks.

    Writes incoming chunks straight to `sounddevice.RawOutputStream` for minimal
    Time-To-First-Audio (TTFA), handles odd-byte chunk splits safely, and retains
    the full PCM buffer so the reply can be replayed or saved without re-synthesis.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 24000,
        channels: int = 1,
        play_to_speakers: bool = True,
    ) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self.play_to_speakers = play_to_speakers
        self._stream: sd.RawOutputStream | None = None
        self._carry = b""
        self._captured = bytearray()

    def __enter__(self) -> PCMStreamPlayer:
        if self.play_to_speakers:
            try:
                self._stream = sd.RawOutputStream(
                    samplerate=self.sample_rate,
                    channels=self.channels,
                    dtype="int16",
                )
                self._stream.start()
            except Exception as exc:  # noqa: BLE001
                raise AudioPlaybackError(
                    f"Failed to open streaming audio output: {exc}"
                ) from exc
        return self

    def write(self, chunk: bytes) -> None:
        """Play and capture the next raw PCM byte chunk."""
        if not chunk:
            return
        frame_bytes = self.channels * 2  # int16 = 2 bytes per sample
        data = self._carry + chunk
        usable = len(data) - (len(data) % frame_bytes)
        self._carry = data[usable:]
        if usable <= 0:
            return
        aligned = data[:usable]
        self._captured.extend(aligned)
        if self._stream is not None:
            try:
                self._stream.write(aligned)
            except Exception as exc:  # noqa: BLE001
                raise AudioPlaybackError(f"Streaming playback error: {exc}") from exc

    @property
    def pcm_bytes(self) -> bytes:
        return bytes(self._captured)

    @property
    def duration_seconds(self) -> float:
        frame_bytes = self.channels * 2
        if self.sample_rate <= 0:
            return 0.0
        return (len(self._captured) / frame_bytes) / float(self.sample_rate)

    def to_wav_bytes(self) -> bytes:
        """Return all captured PCM frames encoded as a playable WAV byte buffer."""
        if not self._captured:
            return b""
        return pcm_to_wav(
            bytes(self._captured),
            sample_rate=self.sample_rate,
            channels=self.channels,
        )

    def close(self, *, abort: bool = False) -> None:
        if self._stream is not None:
            try:
                if abort:
                    self._stream.abort()
                else:
                    self._stream.stop()
            finally:
                self._stream.close()
                self._stream = None

    def __exit__(self, exc_type: object, *_: object) -> None:
        self.close(abort=exc_type is not None)


def decode_audio(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode WAV/MP3/OGG/FLAC bytes into float32 PCM samples and sample rate."""
    if not audio_bytes:
        raise AudioPlaybackError("Cannot decode empty audio payload.")
    try:
        data, sample_rate = sf.read(io.BytesIO(audio_bytes), dtype="float32")
    except Exception as exc:  # noqa: BLE001
        raise AudioPlaybackError(f"Failed to decode audio bytes: {exc}") from exc
    return np.asarray(data, dtype=np.float32), int(sample_rate)


def get_audio_duration(audio_bytes: bytes) -> float:
    """Return audio duration in seconds from encoded audio bytes."""
    data, sample_rate = decode_audio(audio_bytes)
    if sample_rate <= 0:
        return 0.0
    return len(data) / float(sample_rate)


def play_audio(audio_bytes: bytes, *, blocking: bool = True) -> float:
    """Play encoded audio bytes through the default local audio output device.

    Returns:
        Duration of the played audio clip in seconds.
    """
    data, sample_rate = decode_audio(audio_bytes)
    duration = len(data) / float(sample_rate) if sample_rate > 0 else 0.0
    try:
        sd.play(data, sample_rate)
        if blocking:
            sd.wait()
    except KeyboardInterrupt:
        sd.stop()
        raise
    except Exception as exc:  # noqa: BLE001
        raise AudioPlaybackError(f"Audio playback failed: {exc}") from exc
    return duration


def stop_audio() -> None:
    """Immediately stop any active `sounddevice` playback."""
    sd.stop()


_SUFFIX_TO_SF_FORMAT: dict[str, str] = {
    ".wav": "WAV",
    ".mp3": "MP3",
    ".ogg": "OGG",
    ".flac": "FLAC",
}


def _detect_audio_format(audio_bytes: bytes) -> str | None:
    """Sniff encoded audio container format from magic header bytes."""
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "WAV"
    if audio_bytes.startswith(b"OggS"):
        return "OGG"
    if audio_bytes.startswith(b"fLaC"):
        return "FLAC"
    if audio_bytes.startswith(b"ID3") or (
        len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
    ):
        return "MP3"
    return None


def save_audio(audio_bytes: bytes, output_path: Path) -> Path:
    """Write audio bytes to disk, converting container format if the suffix differs."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    target_format = _SUFFIX_TO_SF_FORMAT.get(output_path.suffix.lower())
    source_format = _detect_audio_format(audio_bytes)

    if target_format and source_format and target_format != source_format:
        data, sample_rate = decode_audio(audio_bytes)
        try:
            sf.write(str(output_path), data, sample_rate, format=target_format)
        except Exception as exc:  # noqa: BLE001
            raise AudioPlaybackError(
                f"Failed to encode audio as {target_format} ({output_path}): {exc}"
            ) from exc
        return output_path

    output_path.write_bytes(audio_bytes)
    return output_path
