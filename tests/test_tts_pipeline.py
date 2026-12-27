"""Tests for Fish Audio TTS integration, LangGraph voice routing, and audio helpers."""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from al_zaeem_ai.audio import (
    PCMStreamPlayer,
    decode_audio,
    get_audio_duration,
    pcm_to_wav,
    save_audio,
)
from al_zaeem_ai.config import DEFAULT_FISH_REFERENCE_ID, Settings
from al_zaeem_ai.graph import AlZaeemBrain
from al_zaeem_ai.tts import AudioFormat, FishTTSError, TTSResult


def _make_sine_wav(duration_seconds: float = 0.25, sample_rate: int = 16000) -> bytes:
    t = np.linspace(0, duration_seconds, int(sample_rate * duration_seconds), endpoint=False)
    samples = (0.1 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sample_rate, format="WAV")
    return buf.getvalue()


class _FakeLLM(BaseChatModel):
    reply_text: str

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
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=self.reply_text))]
        )


class _FakeTTS:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls: list[dict[str, Any]] = []
        self._wav = _make_sine_wav(0.25, 16000)

    def synthesize(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        audio_format: AudioFormat | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        self.calls.append(
            {
                "text": text,
                "model": model,
                "reference_id": reference_id,
                "audio_format": audio_format,
                "speed": speed,
            }
        )
        if self.fail:
            raise FishTTSError("Simulated Fish Audio rate limit")
        return TTSResult(
            audio_bytes=self._wav,
            audio_format="wav",
            model=model or "s3-pro-free",
            reference_id=reference_id,
            duration_seconds=get_audio_duration(self._wav),
        )


def test_audio_decode_duration_and_save(tmp_path: Path) -> None:
    wav_bytes = _make_sine_wav(0.5, 16000)
    samples, sr = decode_audio(wav_bytes)
    assert sr == 16000
    assert len(samples) == 8000
    assert abs(get_audio_duration(wav_bytes) - 0.5) < 0.01

    out_path = save_audio(wav_bytes, tmp_path / "nested" / "clip.wav")
    assert out_path.exists()
    assert out_path.read_bytes() == wav_bytes

    mp3_path = save_audio(wav_bytes, tmp_path / "nested" / "clip.mp3")
    assert mp3_path.exists()
    mp3_bytes = mp3_path.read_bytes()
    assert not mp3_bytes.startswith(b"RIFF")
    dec_samples, dec_sr = decode_audio(mp3_bytes)
    assert dec_sr == 16000
    assert abs(len(dec_samples) / float(dec_sr) - 0.5) < 0.05


def test_langgraph_text_to_voice_node_and_save_dir(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        memory_db_path=tmp_path / "mem.db",
        voice_enabled=True,
    )
    fake_llm = _FakeLLM(reply_text="[friendly] أهلاً بيك يا سيدي! إزيك؟")
    fake_tts = _FakeTTS()
    audio_dir = tmp_path / "clips"

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        tts=fake_tts,
        enable_voice=True,
        persist_memory=True,
        save_audio_dir=audio_dir,
    ) as brain:
        reply = brain.chat("إزيك يا زعيم؟", thread_id="voice-1")

    assert reply.tts_error is None
    assert reply.audio_bytes is not None
    assert reply.audio_format == "wav"
    assert reply.audio_duration is not None and reply.audio_duration > 0.2
    assert reply.audio_path is not None and reply.audio_path.exists()
    assert len(fake_tts.calls) == 1
    assert fake_tts.calls[0]["model"] == "s3-pro-free"
    assert fake_tts.calls[0]["reference_id"] == DEFAULT_FISH_REFERENCE_ID
    assert fake_tts.calls[0]["text"] == "[friendly] أهلاً بيك يا سيدي! إزيك؟"


def test_langgraph_skips_tts_when_voice_disabled(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "mem.db")
    fake_llm = _FakeLLM(reply_text="[calm] تمام يا بطل.")
    fake_tts = _FakeTTS()

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        tts=fake_tts,
        enable_voice=False,
        persist_memory=False,
    ) as brain:
        reply = brain.chat("مرحبا", synthesize_voice=False)

    assert reply.plain_text == "تمام يا بطل."
    assert reply.audio_bytes is None
    assert reply.tts_error is None
    assert len(fake_tts.calls) == 0


def test_langgraph_gracefully_handles_tts_failure(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "mem.db")
    fake_llm = _FakeLLM(reply_text="[warm] مفيش مشكلة خالص!")
    fake_tts = _FakeTTS(fail=True)

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        tts=fake_tts,
        enable_voice=True,
        persist_memory=False,
    ) as brain:
        reply = brain.chat("جرب ترد")

    assert reply.plain_text == "مفيش مشكلة خالص!"
    assert reply.audio_bytes is None
    assert reply.tts_error == "Simulated Fish Audio rate limit"


def test_pcm_stream_player_handles_odd_byte_splits_and_wav_export() -> None:
    samples = (np.sin(np.linspace(0, 2 * np.pi * 10, 2400)) * 8000).astype("<i2")
    raw_pcm = samples.tobytes()

    with PCMStreamPlayer(sample_rate=24000, play_to_speakers=False) as player:
        # Feed odd-sized slices to verify int16 sample alignment carry-over
        player.write(raw_pcm[:101])
        player.write(raw_pcm[101:333])
        player.write(raw_pcm[333:])

    assert player.pcm_bytes == raw_pcm
    assert abs(player.duration_seconds - 0.1) < 0.005
    wav_bytes = player.to_wav_bytes()
    assert wav_bytes[:4] == b"RIFF"
    assert abs(get_audio_duration(wav_bytes) - 0.1) < 0.005
    assert pcm_to_wav(raw_pcm, sample_rate=24000) == wav_bytes


class _StreamingFakeLLM(_FakeLLM):
    chunks: list[str] = []

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        for piece in self.chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class _StreamingFakeTTS(_FakeTTS):
    def __init__(self, *, fail_ws: bool = False) -> None:
        super().__init__()
        self.fail_ws = fail_ws
        self.ws_texts: list[str] = []
        self.http_texts: list[str] = []
        self._pcm = (np.zeros(2400, dtype="<i2")).tobytes()

    def stream_websocket_pcm(
        self,
        text_chunks: Iterable[str],
        *,
        model: str | None = None,
        reference_id: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        collected = "".join(text_chunks)
        self.ws_texts.append(collected)
        if self.fail_ws:
            raise FishTTSError("WebSocket unavailable")
        yield self._pcm[:1201]
        yield self._pcm[1201:]

    def stream_pcm(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        self.http_texts.append(text)
        yield self._pcm


def test_chat_stream_voice_websocket_filters_think_and_persists(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "stream.db")
    llm = _StreamingFakeLLM(
        reply_text="[friendly] Hey there!",
        chunks=["<think>internal</think>", "[friendly] ", "**Hey** ", "there!"],
    )
    tts = _StreamingFakeTTS()
    seen_tokens: list[str] = []

    with AlZaeemBrain(
        settings=settings,
        llm=llm,
        tts=tts,
        enable_voice=True,
        persist_memory=True,
    ) as brain:
        reply = brain.chat_stream_voice(
            "Hi!",
            thread_id="stream-1",
            play_to_speakers=False,
            on_token=seen_tokens.append,
        )
        history = brain.get_history(thread_id="stream-1")

    assert reply.tts_error is None
    assert reply.audio_bytes is not None and reply.audio_format == "wav"
    assert reply.ttft_seconds is not None and reply.ttfa_seconds is not None
    assert "".join(seen_tokens) == "Hey there!"
    assert "[" not in "".join(seen_tokens)
    assert "<think>" not in "".join(seen_tokens)
    assert "**" not in "".join(seen_tokens)
    assert tts.ws_texts == ["[friendly] Hey there!"]
    assert len(history) == 2


def test_chat_stream_voice_falls_back_to_http_pcm(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "fallback.db")
    llm = _StreamingFakeLLM(
        reply_text="[calm] Stay focused.",
        chunks=["[calm] ", "Stay focused."],
    )
    tts = _StreamingFakeTTS(fail_ws=True)

    with AlZaeemBrain(
        settings=settings,
        llm=llm,
        tts=tts,
        enable_voice=True,
        persist_memory=False,
    ) as brain:
        reply = brain.chat_stream_voice(
            "Give me a tip.",
            play_to_speakers=False,
        )

    assert reply.tts_error is None
    assert reply.audio_bytes is not None
    assert len(tts.http_texts) == 1
    assert "Stay focused." in tts.http_texts[0]


class _MultiTurnStreamingFakeLLM(BaseChatModel):
    turn_chunks: list[list[str]]
    turn_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "multi-turn-streaming-fake-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        idx = min(self.turn_index, len(self.turn_chunks) - 1)
        self.turn_index += 1
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="".join(self.turn_chunks[idx])))]
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        idx = min(self.turn_index, len(self.turn_chunks) - 1)
        self.turn_index += 1
        for piece in self.turn_chunks[idx]:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class _HandshakeFailTTS(_StreamingFakeTTS):
    """Simulates a WebSocket failure during connect (before reading any LLM tokens)."""

    def __init__(self, *, fail_on_call: int = 2) -> None:
        super().__init__(fail_ws=False)
        self.fail_on_call = fail_on_call
        self.ws_call_count = 0

    def stream_websocket_pcm(
        self,
        text_chunks: Iterable[str],
        *,
        model: str | None = None,
        reference_id: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        self.ws_call_count += 1
        if self.ws_call_count == self.fail_on_call:
            # Raise immediately BEFORE iterating text_chunks (simulating handshake failure)
            raise FishTTSError("WebSocket handshake failed")
        return super().stream_websocket_pcm(
            text_chunks,
            model=model,
            reference_id=reference_id,
            sample_rate=sample_rate,
            speed=speed,
        )


def test_ws_handshake_failure_drains_llm_and_never_replays_prior_turn(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "ws_handshake.db")
    llm = _MultiTurnStreamingFakeLLM(
        turn_chunks=[
            ["[friendly] ", "First turn reply."],
            ["[confident] ", "Second turn reply."],
        ]
    )
    tts = _HandshakeFailTTS(fail_on_call=2)
    turn2_tokens: list[str] = []

    with AlZaeemBrain(
        settings=settings,
        llm=llm,
        tts=tts,
        enable_voice=True,
        persist_memory=True,
    ) as brain:
        r1 = brain.chat_stream_voice("First?", thread_id="t1", play_to_speakers=False)
        r2 = brain.chat_stream_voice(
            "Second?",
            thread_id="t1",
            play_to_speakers=False,
            on_token=turn2_tokens.append,
        )
        history = brain.get_history(thread_id="t1")

    assert r1.plain_text == "First turn reply."
    assert r2.tts_error is None
    assert r2.plain_text == "Second turn reply."
    assert "".join(turn2_tokens) == "Second turn reply."
    assert tts.http_texts == ["[confident] Second turn reply."]
    assert len(history) == 4


def test_save_audio_dir_avoids_same_second_collisions(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "save_dir.db")
    llm = _FakeLLM(reply_text="[friendly] Quick reply.")
    tts = _FakeTTS()
    audio_dir = tmp_path / "clips"

    with AlZaeemBrain(
        settings=settings,
        llm=llm,
        tts=tts,
        enable_voice=True,
        persist_memory=False,
        save_audio_dir=audio_dir,
    ) as brain:
        r1 = brain.chat("One", thread_id="rapid")
        r2 = brain.chat("Two", thread_id="rapid")

    assert r1.audio_path is not None and r2.audio_path is not None
    assert r1.audio_path != r2.audio_path
    assert len(list(audio_dir.glob("*.wav"))) == 2
