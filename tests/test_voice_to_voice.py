"""Tests for full Voice-to-Voice LangGraph pipeline (`faster-whisper` -> Ollama -> Fish Audio)."""

from __future__ import annotations

import io
import threading
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from rich.console import Console

import al_zaeem_ai.cli as cli_mod
import al_zaeem_ai.recorder as recorder_mod
from al_zaeem_ai.audio import get_audio_duration
from al_zaeem_ai.config import (
    DEFAULT_FISH_REFERENCE_ID,
    DEFAULT_WHISPER_ARABIC_PROMPT,
    DEFAULT_WHISPER_MODEL,
    Settings,
)
from al_zaeem_ai.graph import AlZaeemBrain
from al_zaeem_ai.stt import (
    FasterWhisperSTT,
    STTError,
    TranscriptionResult,
    _to_mono_float32_16k,
)
from al_zaeem_ai.tts import AudioFormat, TTSResult


def _make_wav_bytes(sample_rate: int = 44100, channels: int = 2, duration: float = 0.25) -> bytes:
    n = int(sample_rate * duration)
    t = np.linspace(0.0, duration, n, endpoint=False)
    mono = (0.15 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    audio = np.column_stack([mono, mono]) if channels == 2 else mono
    buf = io.BytesIO()
    sf.write(buf, audio, sample_rate, format="WAV")
    return buf.getvalue()


class _FakeLLM(BaseChatModel):
    seen_inputs: list[list[BaseMessage]] = []
    reply_text: str = "[friendly] أهلاً بيك يا بطل!"

    @property
    def _llm_type(self) -> str:
        return "fake-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_inputs.append(list(messages))
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.reply_text))]
        )


class _FakeSTT:
    def __init__(self, transcript: str = "إزيك يا زعيم؟", *, fail: bool = False) -> None:
        self.transcript = transcript
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def transcribe(
        self,
        audio: np.ndarray | bytes | Path,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append({"audio": audio, "sample_rate": sample_rate, "language": language})
        if self.fail:
            raise STTError("Simulated STT error")
        return TranscriptionResult(
            text=self.transcript,
            language="ar",
            language_probability=0.98,
            duration_seconds=1.2,
        )


class _FakeTTS:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        self._wav = _make_wav_bytes(sample_rate=16000, channels=1, duration=0.2)

    def synthesize(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        audio_format: AudioFormat | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        self.calls.append({"text": text, "model": model, "reference_id": reference_id})
        return TTSResult(
            audio_bytes=self._wav,
            audio_format="wav",
            model=model or "s3-pro-free",
            reference_id=reference_id,
            duration_seconds=get_audio_duration(self._wav),
        )


def test_whisper_audio_resampling_and_downmix() -> None:
    stereo_44k = _make_wav_bytes(sample_rate=44100, channels=2, duration=0.5)
    samples, duration = _to_mono_float32_16k(stereo_44k)
    assert samples.ndim == 1
    assert samples.dtype == np.float32
    assert abs(len(samples) - 8000) <= 2
    assert abs(duration - 0.5) < 0.01


def test_whisper_resampling_rejects_aliasing() -> None:
    sr_in = 44100
    t = np.linspace(0.0, 0.5, int(sr_in * 0.5), endpoint=False, dtype=np.float32)
    # 440 Hz in-band + 15000 Hz above 8 kHz Nyquist (would alias to 1000 Hz without LPF)
    mixed = (0.5 * np.sin(2 * np.pi * 440.0 * t) + 0.5 * np.sin(2 * np.pi * 15000.0 * t)).astype(
        np.float32
    )
    resampled, _ = _to_mono_float32_16k(mixed, sample_rate=sr_in)
    freqs = np.fft.rfftfreq(len(resampled), 1.0 / 16000.0)
    spectrum = np.abs(np.fft.rfft(resampled))
    mag_440 = float(spectrum[np.argmin(np.abs(freqs - 440.0))])
    mag_1000 = float(spectrum[np.argmin(np.abs(freqs - 1000.0))])
    assert mag_440 / max(mag_1000, 1e-9) > 100.0


def test_whisper_settings_defaults(monkeypatch) -> None:
    monkeypatch.delenv("WHISPER_LANGUAGE", raising=False)
    monkeypatch.setenv("WHISPER_MODEL", "")
    settings = Settings(_env_file=None)
    assert settings.whisper_model == DEFAULT_WHISPER_MODEL
    assert settings.whisper_language is None
    assert settings.whisper_initial_prompt is None

    stt = FasterWhisperSTT(settings)
    assert stt._resolve_initial_prompt(None) is None
    assert stt._resolve_initial_prompt("en") is None
    assert stt._resolve_initial_prompt("ar") == DEFAULT_WHISPER_ARABIC_PROMPT

    custom = Settings(_env_file=None, whisper_initial_prompt="Custom prompt")
    assert FasterWhisperSTT(custom)._resolve_initial_prompt(None) == "Custom prompt"

    monkeypatch.setenv("WHISPER_LANGUAGE", "auto")
    assert Settings(_env_file=None).whisper_language is None


def test_full_voice_to_voice_langgraph_pipeline(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "mem.db")
    fake_llm = _FakeLLM(seen_inputs=[], reply_text="[excited] أهلاً بيك يا سيدي!")
    fake_stt = _FakeSTT(transcript="إزيك يا زعيم؟")
    fake_tts = _FakeTTS()

    mic_waveform = np.zeros(16000, dtype=np.float32)

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        stt=fake_stt,
        tts=fake_tts,
        enable_voice=True,
        persist_memory=True,
    ) as brain:
        reply = brain.chat_voice(mic_waveform, sample_rate=16000, thread_id="v2v-1")
        history = brain.get_history(thread_id="v2v-1")

    assert reply.stt_error is None
    assert reply.user_text == "إزيك يا زعيم؟"
    assert reply.detected_language == "ar"
    assert reply.plain_text == "أهلاً بيك يا سيدي!"
    assert reply.tts_text == "[excited] أهلاً بيك يا سيدي!"
    assert reply.audio_bytes is not None
    assert reply.tts_reference_id == DEFAULT_FISH_REFERENCE_ID
    assert len(fake_stt.calls) == 1
    assert len(fake_llm.seen_inputs) == 1
    assert len(fake_tts.calls) == 1
    assert len(history) == 2
    assert history[0].content == "إزيك يا زعيم؟"


def test_voice_to_voice_skips_llm_and_tts_on_empty_speech(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "mem.db")
    fake_llm = _FakeLLM(seen_inputs=[])
    fake_stt = _FakeSTT(transcript="   ")
    fake_tts = _FakeTTS()

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        stt=fake_stt,
        tts=fake_tts,
        enable_voice=True,
        persist_memory=False,
    ) as brain:
        reply = brain.chat_voice(np.zeros(8000, dtype=np.float32))

    assert reply.stt_error is not None
    assert reply.plain_text == ""
    assert reply.audio_bytes is None
    assert len(fake_llm.seen_inputs) == 0
    assert len(fake_tts.calls) == 0


def test_voice_to_voice_handles_stt_error_gracefully(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "mem.db")
    fake_llm = _FakeLLM(seen_inputs=[])
    fake_stt = _FakeSTT(fail=True)
    fake_tts = _FakeTTS()

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        stt=fake_stt,
        tts=fake_tts,
        enable_voice=True,
        persist_memory=False,
    ) as brain:
        reply = brain.chat_voice(np.zeros(8000, dtype=np.float32))

    assert reply.stt_error == "Simulated STT error"
    assert reply.audio_bytes is None
    assert len(fake_llm.seen_inputs) == 0
    assert len(fake_tts.calls) == 0


def test_record_push_to_talk_timeout_leaves_no_leaked_threads(monkeypatch) -> None:
    class _FakeInputStream:
        def __init__(self, *, callback, samplerate, **kwargs: Any) -> None:
            self._callback = callback
            self._sr = samplerate

        def __enter__(self) -> _FakeInputStream:
            self._callback(np.full((800, 1), 0.1, dtype=np.float32), 800, None, None)
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(recorder_mod.sd, "InputStream", _FakeInputStream)
    before_threads = threading.active_count()
    rec = recorder_mod.record_push_to_talk(sample_rate=16000, max_seconds=0.06)
    after_threads = threading.active_count()

    assert not rec.cancelled
    assert len(rec.audio) == 800
    assert after_threads == before_threads


def test_record_until_silence_captures_immediate_speech_during_calibration(monkeypatch) -> None:
    # 8 speech blocks immediately at t=0 (during 0.25s calibration), then 8 silent blocks
    frames = [np.full((800, 1), 0.2, dtype=np.float32) for _ in range(8)] + [
        np.zeros((800, 1), dtype=np.float32) for _ in range(10)
    ]

    class _FakeInputStream:
        def __init__(self, *, callback, **kwargs: Any) -> None:
            self._callback = callback

        def __enter__(self) -> _FakeInputStream:
            for block in frames:
                self._callback(block, len(block), None, None)
            return self

        def __exit__(self, *_: object) -> None:
            return None

    monkeypatch.setattr(recorder_mod.sd, "InputStream", _FakeInputStream)
    rec = recorder_mod.record_until_silence(
        sample_rate=16000,
        silence_threshold=0.015,
        silence_duration=0.3,
        min_speech_seconds=0.2,
        calibration_seconds=0.25,
    )
    assert not rec.cancelled
    assert rec.duration_seconds >= 0.4


def test_cli_banner_renders_stt_info_and_bilingual_prompts(monkeypatch) -> None:
    buf = io.StringIO()
    test_console = Console(file=buf, force_terminal=False, width=120)
    monkeypatch.setattr(cli_mod, "console", test_console)

    settings = Settings(_env_file=None, default_language="auto")
    cli_mod._render_banner(
        settings,
        "thread-1",
        mode_label="Push-to-Talk Voice-to-Voice",
        stt_info="cpu/int8",
        voice_on=True,
        fish_key_present=True,
    )
    banner_out = buf.getvalue()
    assert "cpu/int8" in banner_out
    assert "Voice-to-Voice" in banner_out

    buf.truncate(0)
    buf.seek(0)
    cli_mod._render_active_prompts(settings)
    prompt_out = buf.getvalue()
    assert "spoken English" in prompt_out
    assert "العامية المصرية" in prompt_out
