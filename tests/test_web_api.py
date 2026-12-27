"""Tests for the Adel Mesh Tamam FastAPI + WebSocket backend and streaming voice API."""

from __future__ import annotations

import io
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from al_zaeem_ai.audio import get_audio_duration
from al_zaeem_ai.config import Settings
from al_zaeem_ai.graph import AlZaeemBrain
from al_zaeem_ai.server import create_app
from al_zaeem_ai.stt import TranscriptionResult
from al_zaeem_ai.tts import AudioFormat, TTSResult


def _make_wav(duration: float = 0.25, sr: int = 16000) -> bytes:
    t = np.linspace(0.0, duration, int(sr * duration), endpoint=False, dtype=np.float32)
    samples = (0.12 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
    buf = io.BytesIO()
    sf.write(buf, samples, sr, format="WAV")
    return buf.getvalue()


class _StreamingFakeLLM(BaseChatModel):
    chunks: list[str]
    seen_system_prompts: list[str] = []

    @property
    def _llm_type(self) -> str:
        return "web-test-streaming-llm"

    def _record_sys(self, messages: list[BaseMessage]) -> None:
        if messages and messages[0].type == "system":
            self.seen_system_prompts.append(str(messages[0].content))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self._record_sys(messages)
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content="".join(self.chunks)))]
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self._record_sys(messages)
        for piece in self.chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


class _FakeSTT:
    def __init__(self, transcript: str = "إزيك يا زعيم؟", lang: str = "ar") -> None:
        self.transcript = transcript
        self.lang = lang
        self.active_device = "cpu"
        self.active_compute_type = "int8"
        self._model = None
        self.calls: list[dict[str, Any]] = []

    def warmup(self) -> tuple[str, str]:
        self._model = object()
        return ("cpu", "int8")

    def transcribe(
        self,
        audio: np.ndarray | bytes | Path,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> TranscriptionResult:
        self.calls.append({"size": len(audio) if isinstance(audio, (bytes, bytearray)) else 0, "language": language})
        return TranscriptionResult(
            text=self.transcript,
            language=self.lang,
            language_probability=0.97,
            duration_seconds=0.8,
        )


class _FakeStreamingTTS:
    def __init__(self) -> None:
        self.pcm = (np.sin(np.linspace(0, 2 * np.pi * 8, 2400)) * 9000).astype("<i2").tobytes()
        self.wav = _make_wav(0.25, 24000)
        self.ws_calls: list[dict[str, Any]] = []
        self.synth_calls: list[dict[str, Any]] = []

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
        self.ws_calls.append({"text": collected, "speed": speed, "sample_rate": sample_rate})
        # Deliberately yield odd-length chunk slices to test 2-byte PCM alignment
        yield self.pcm[:1001]
        yield self.pcm[1001:]

    def synthesize(
        self,
        text: str,
        *,
        model: str | None = None,
        reference_id: str | None = None,
        audio_format: AudioFormat | None = None,
        speed: float | None = None,
    ) -> TTSResult:
        self.synth_calls.append({"text": text, "speed": speed})
        return TTSResult(
            audio_bytes=self.wav,
            audio_format="wav",
            model=model or "s3-pro-free",
            reference_id=reference_id,
            duration_seconds=get_audio_duration(self.wav),
        )


def _make_client(tmp_path: Path, chunks: list[str] | None = None) -> tuple[TestClient, AlZaeemBrain, _StreamingFakeLLM, _FakeSTT, _FakeStreamingTTS]:
    settings = Settings(_env_file=None, memory_db_path=tmp_path / "web_test.db")
    llm = _StreamingFakeLLM(
        chunks=chunks or ["[excited] ", "أهلاً ", "بيك يا سيدي!"],
        seen_system_prompts=[],
    )
    stt = _FakeSTT()
    tts = _FakeStreamingTTS()
    brain = AlZaeemBrain(
        settings=settings,
        llm=llm,
        stt=stt,
        tts=tts,
        enable_voice=True,
        persist_memory=True,
    )
    app = create_app(brain=brain, settings=settings)
    return TestClient(app), brain, llm, stt, tts


def test_web_index_avatar_health_and_config(tmp_path: Path) -> None:
    client, brain, _, _, _ = _make_client(tmp_path)
    with brain:
        idx = client.get("/")
        assert idx.status_code == 200
        assert "Adel Mesh Tamam" in idx.text

        hz = client.get("/healthz")
        assert hz.status_code == 200
        assert hz.json() == {"status": "ok"}

        avatar = client.get("/api/avatar")
        assert avatar.status_code == 200
        assert avatar.headers["content-type"].startswith("image/jpeg")
        assert len(avatar.content) > 1000

        health = client.get("/api/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["app_name"] == "Adel Mesh Tamam"
        assert hdata["tts"]["configured"] is True

        warm = client.post("/api/stt/warmup")
        assert warm.status_code == 200
        assert warm.json()["warmed"] is True

        cfg = client.get("/api/config")
        assert cfg.status_code == 200
        assert cfg.json()["voice_enabled"] is True

        patched = client.patch(
            "/api/config",
            json={"language": "Egyptian Arabic", "tts_speed": 1.15, "show_fish_tags": False},
        )
        assert patched.status_code == 200
        pdata = patched.json()
        assert pdata["language"] == "Egyptian Arabic"
        assert pdata["tts_speed"] == 1.15
        assert pdata["show_fish_tags"] is False


def test_threads_crud_and_sqlite_persistence(tmp_path: Path) -> None:
    client, brain, _, _, _ = _make_client(tmp_path)
    with brain:
        created = client.post("/api/threads", json={"title": "First Session"}).json()
        tid = created["thread_id"]
        assert created["title"] == "First Session"

        listed = client.get("/api/threads").json()["threads"]
        assert any(t["thread_id"] == tid for t in listed)

        renamed = client.patch(f"/api/threads/{tid}", json={"title": "Renamed Chat"}).json()
        assert renamed["title"] == "Renamed Chat"

        deleted = client.delete(f"/api/threads/{tid}").json()
        assert deleted["deleted"] is True

        listed_after = client.get("/api/threads").json()["threads"]
        assert all(t["thread_id"] != tid for t in listed_after)


def test_websocket_streaming_text_pcm_and_audio_download(tmp_path: Path) -> None:
    client, brain, llm, _, tts = _make_client(
        tmp_path, chunks=["[warm] ", "Hello ", "there, friend!"]
    )
    with brain:
        created = client.post("/api/threads", json={"title": "Stream Test"}).json()
        tid = created["thread_id"]

        events: list[dict[str, Any]] = []
        pcm_frames: list[bytes] = []

        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json(
                {
                    "type": "text",
                    "thread_id": tid,
                    "text": "Hi Adel!",
                    "voice": True,
                    "language": "English",
                    "speed": 1.1,
                }
            )
            while True:
                raw = ws.receive()
                if raw.get("bytes") is not None:
                    pcm_frames.append(raw["bytes"])
                    continue
                import json

                ev = json.loads(raw["text"])
                events.append(ev)
                if ev["type"] == "status" and ev["stage"] == "idle":
                    break

        event_types = [e["type"] for e in events]
        assert "emotion" in event_types
        assert "token" in event_types
        assert "audio_start" in event_types
        assert "audio_end" in event_types
        assert "done" in event_types

        # All binary PCM frames must be 2-byte aligned (int16)
        assert len(pcm_frames) >= 1
        assert all(len(f) % 2 == 0 for f in pcm_frames)
        assert sum(len(f) for f in pcm_frames) == len(tts.pcm)
        assert tts.ws_calls[0]["speed"] == 1.1
        assert "spoken English" in llm.seen_system_prompts[0]

        done_ev = next(e for e in events if e["type"] == "done")
        assert done_ev["plain_text"] == "Hello there, friend!"
        assert done_ev["emotion_tag"] == "warm"
        assert done_ev["audio_url"] is not None
        assert done_ev["timings"]["ttft_seconds"] is not None
        assert done_ev["timings"]["ttfa_seconds"] is not None

        # Verify cached audio download (WAV & MP3 conversion)
        wav_resp = client.get(f"{done_ev['audio_url']}?download=1")
        assert wav_resp.status_code == 200
        assert wav_resp.content[:4] == b"RIFF"
        assert "attachment" in wav_resp.headers["content-disposition"]

        mp3_resp = client.get(f"{done_ev['audio_url']}?format=mp3")
        assert mp3_resp.status_code == 200
        assert mp3_resp.headers["content-type"] == "audio/mpeg"

        # Verify persisted messages endpoint reflects the completed turn + cached audio_url
        msgs = client.get(f"/api/threads/{tid}/messages").json()["messages"]
        assert len(msgs) == 2
        assert msgs[0]["role"] == "user"
        assert msgs[1]["role"] == "assistant"
        assert msgs[1]["plain_text"] == "Hello there, friend!"
        assert msgs[1]["audio_url"] == done_ev["audio_url"]


def test_websocket_streaming_voice_to_voice_and_on_demand_replay(tmp_path: Path) -> None:
    client, brain, _, stt, tts = _make_client(
        tmp_path, chunks=["[friendly] ", "أهلاً ", "بيك يا بطل!"]
    )
    with brain:
        tid = "v2v-web-thread"
        wav_in = _make_wav(0.3, 16000)

        events: list[dict[str, Any]] = []
        pcm_frames: list[bytes] = []

        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json(
                {
                    "type": "voice_start",
                    "thread_id": tid,
                    "voice": True,
                    "language": "auto",
                    "sample_rate": 16000,
                }
            )
            ws.send_bytes(wav_in)
            ws.send_json({"type": "voice_end"})

            while True:
                raw = ws.receive()
                if raw.get("bytes") is not None:
                    pcm_frames.append(raw["bytes"])
                    continue
                import json

                ev = json.loads(raw["text"])
                events.append(ev)
                if ev["type"] == "status" and ev["stage"] == "idle":
                    break

        assert len(stt.calls) == 1
        transcript_ev = next(e for e in events if e["type"] == "transcript")
        assert transcript_ev["text"] == "إزيك يا زعيم؟"
        assert transcript_ev["language"] == "ar"

        done_ev = next(e for e in events if e["type"] == "done")
        assert done_ev["plain_text"] == "أهلاً بيك يا بطل!"
        assert done_ev["timings"]["stt_seconds"] is not None
        assert len(pcm_frames) >= 1

        # Test on-demand replay synthesis endpoint for historical messages
        replay = client.post(
            "/api/tts/synthesize",
            json={"text": "[friendly] أهلاً بيك يا بطل!", "speed": 1.05},
        )
        assert replay.status_code == 200
        rdata = replay.json()
        assert rdata["audio_url"].startswith("/api/audio/")
        assert len(tts.synth_calls) == 1
        assert tts.synth_calls[0]["speed"] == 1.05
