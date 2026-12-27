"""FastAPI + WebSocket backend for the Adel Mesh Tamam voice studio web app."""

from __future__ import annotations

import argparse
import asyncio
import io
import threading
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

import soundfile as sf
import uvicorn
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from al_zaeem_ai.audio import AudioPlaybackError, decode_audio
from al_zaeem_ai.config import (
    RECOMMENDED_OPENROUTER_FREE_MODELS,
    Settings,
    get_settings,
)
from al_zaeem_ai.graph import AlZaeemBrain, BrainReply, _extract_leading_emotion, _extract_text_content
from al_zaeem_ai.llm import LLMProvider, check_ollama_health, check_openrouter_health
from al_zaeem_ai.tts import FishTTSError
from al_zaeem_ai.tts_sanitizer import sanitize_for_fish_audio, strip_fish_tags

WEB_DIR = Path(__file__).resolve().parent / "web"
AVATAR_ASSET_PATH = WEB_DIR / "assets" / "AdelMeshTamam.jpeg"
MAX_AUDIO_CACHE_ITEMS = 64
MAX_UPLOAD_AUDIO_BYTES = 20 * 1024 * 1024  # 20 MB guard


class CreateThreadRequest(BaseModel):
    title: str | None = Field(default=None, max_length=80)


class RenameThreadRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=80)


class ConfigUpdateRequest(BaseModel):
    llm_provider: Literal["ollama", "openrouter"] | None = None
    openrouter_model: str | None = Field(default=None, min_length=2, max_length=160)
    voice_enabled: bool | None = None
    language: Literal["auto", "English", "Egyptian Arabic"] | None = None
    show_fish_tags: bool | None = None
    tts_speed: float | None = Field(default=None, ge=0.5, le=2.0)
    hands_free_silence_duration: float | None = Field(default=None, ge=0.4, le=4.0)
    hands_free_silence_threshold: float | None = Field(default=None, ge=0.003, le=0.15)


class SynthesizeReplayRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=2000)
    speed: float | None = Field(default=None, ge=0.5, le=2.0)


class _AudioCache:
    """Thread-safe bounded LRU cache for synthesized turn audio clips."""

    def __init__(self, max_items: int = MAX_AUDIO_CACHE_ITEMS) -> None:
        self._max_items = max_items
        self._lock = threading.Lock()
        self._store: OrderedDict[str, tuple[bytes, str]] = OrderedDict()

    def put(self, audio_bytes: bytes, audio_format: str = "wav") -> str:
        audio_id = uuid.uuid4().hex[:16]
        with self._lock:
            self._store[audio_id] = (audio_bytes, audio_format)
            self._store.move_to_end(audio_id)
            while len(self._store) > self._max_items:
                self._store.popitem(last=False)
        return audio_id

    def get(self, audio_id: str) -> tuple[bytes, str] | None:
        with self._lock:
            item = self._store.get(audio_id)
            if item is not None:
                self._store.move_to_end(audio_id)
            return item


def _resolve_avatar_path() -> Path | None:
    if AVATAR_ASSET_PATH.exists():
        return AVATAR_ASSET_PATH
    root_candidate = Path.cwd() / "AdelMeshTamam.jpeg"
    if root_candidate.exists():
        return root_candidate
    pkg_root_candidate = Path(__file__).resolve().parents[2] / "AdelMeshTamam.jpeg"
    if pkg_root_candidate.exists():
        return pkg_root_candidate
    return None


def _encode_audio_format(audio_bytes: bytes, source_fmt: str, target_fmt: str) -> tuple[bytes, str]:
    """Convert cached WAV/MP3 bytes on demand for browser downloads."""
    src = source_fmt.lower()
    dst = target_fmt.lower()
    if dst == src:
        media = "audio/wav" if dst == "wav" else "audio/mpeg"
        return audio_bytes, media

    if dst not in {"wav", "mp3"}:
        raise HTTPException(status_code=400, detail=f"Unsupported audio format: {target_fmt}")

    try:
        samples, sr = decode_audio(audio_bytes)
        buf = io.BytesIO()
        sf.write(buf, samples, sr, format="WAV" if dst == "wav" else "MP3")
        media = "audio/wav" if dst == "wav" else "audio/mpeg"
        return buf.getvalue(), media
    except AudioPlaybackError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f"Audio conversion failed: {exc}") from exc


def create_app(
    *,
    brain: AlZaeemBrain | None = None,
    settings: Settings | None = None,
    persist_memory: bool = True,
    default_provider: LLMProvider | None = None,
    default_model: str | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application for Adel Mesh Tamam."""
    app_settings = settings or (brain.settings if brain is not None else get_settings())
    owns_brain = brain is None

    initial_provider: LLMProvider = (
        default_provider
        or (brain.llm_provider if brain is not None else app_settings.llm_provider)
    )
    initial_openrouter_model = (
        default_model
        if initial_provider == "openrouter" and default_model
        else app_settings.openrouter_model
    )
    initial_ollama_model = (
        default_model
        if initial_provider == "ollama" and default_model
        else app_settings.ollama_model
    )

    fish_key_present = bool(
        (brain.tts is not None)
        if brain is not None
        else (
            app_settings.fish_api_key
            and app_settings.fish_api_key.get_secret_value().strip()
        )
    )
    openrouter_key_present = bool(
        app_settings.openrouter_api_key
        and app_settings.openrouter_api_key.get_secret_value().strip()
    )

    runtime_config: dict[str, Any] = {
        "llm_provider": initial_provider,
        "openrouter_model": initial_openrouter_model,
        "ollama_model": initial_ollama_model,
        "voice_enabled": bool(app_settings.voice_enabled and fish_key_present),
        "language": (
            app_settings.default_language
            if app_settings.default_language in {"auto", "English", "Egyptian Arabic"}
            else "auto"
        ),
        "show_fish_tags": True,
        "tts_speed": float(app_settings.fish_tts_speed),
        "hands_free_silence_duration": float(app_settings.mic_silence_duration),
        "hands_free_silence_threshold": float(app_settings.mic_silence_threshold),
    }

    audio_cache = _AudioCache()
    # Map (thread_id, msg_index) -> metadata (audio_id, timings, emotion_tag) for session messages
    message_meta_cache: dict[tuple[str, int], dict[str, Any]] = {}
    brain_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI):
        if app_instance.state.brain is None:
            app_instance.state.brain = AlZaeemBrain(
                settings=app_settings,
                llm_provider=initial_provider,
                llm_model=(
                    initial_openrouter_model
                    if initial_provider == "openrouter"
                    else initial_ollama_model
                ),
                persist_memory=persist_memory,
            )
        try:
            yield
        finally:
            if owns_brain and app_instance.state.brain is not None:
                app_instance.state.brain.close()
                app_instance.state.brain = None

    app = FastAPI(
        title="Adel Mesh Tamam — Voice AI Studio",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.brain = brain
    app.state.settings = app_settings
    app.state.runtime_config = runtime_config
    app.state.audio_cache = audio_cache

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    def _get_brain() -> AlZaeemBrain:
        active = app.state.brain
        if active is None:
            raise HTTPException(status_code=503, detail="Assistant engine is not initialized.")
        return active

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        index_file = WEB_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    @app.get("/api/avatar")
    async def get_avatar() -> FileResponse:
        path = _resolve_avatar_path()
        if path is None:
            raise HTTPException(status_code=404, detail="AdelMeshTamam avatar image not found.")
        return FileResponse(path, media_type="image/jpeg")

    def _active_model() -> str:
        return (
            str(runtime_config["openrouter_model"])
            if runtime_config["llm_provider"] == "openrouter"
            else str(runtime_config["ollama_model"])
        )

    @app.get("/healthz", include_in_schema=False)
    async def healthz() -> dict[str, str]:
        """Lightweight liveness probe for container orchestrators (no external calls)."""
        _get_brain()
        return {"status": "ok"}

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        active_brain = _get_brain()
        ollama, openrouter = await asyncio.gather(
            asyncio.to_thread(check_ollama_health, app_settings, 2.0),
            asyncio.to_thread(
                check_openrouter_health,
                app_settings,
                3.0,
                model=str(runtime_config["openrouter_model"]),
            ),
        )
        stt_device = getattr(active_brain.stt, "active_device", None) or app_settings.whisper_device
        stt_compute = (
            getattr(active_brain.stt, "active_compute_type", None)
            or app_settings.whisper_compute_type
        )
        return {
            "status": "ok",
            "app_name": "Adel Mesh Tamam",
            "active_provider": runtime_config["llm_provider"],
            "active_model": _active_model(),
            "ollama": {
                "reachable": ollama.reachable,
                "model": runtime_config["ollama_model"],
                "model_installed": ollama.model_installed,
                "reasoning": app_settings.ollama_reasoning,
                "error": ollama.error,
            },
            "openrouter": {
                "reachable": openrouter.reachable,
                "api_key_configured": openrouter.api_key_configured,
                "key_valid": openrouter.key_valid,
                "model": runtime_config["openrouter_model"],
                "fallbacks": list(app_settings.openrouter_fallback_list),
                "error": openrouter.error,
            },
            "tts": {
                "configured": active_brain.tts is not None,
                "model": app_settings.fish_tts_model,
                "reference_id": app_settings.fish_reference_id,
                "latency_mode": app_settings.fish_tts_latency,
                "sample_rate": app_settings.fish_stream_sample_rate,
            },
            "stt": {
                "model": app_settings.whisper_model,
                "device": stt_device,
                "compute_type": stt_compute,
                "warmed": getattr(active_brain.stt, "_model", None) is not None,
            },
        }

    @app.post("/api/stt/warmup")
    async def warmup_stt() -> dict[str, Any]:
        active_brain = _get_brain()
        t0 = time.monotonic()
        info = await asyncio.to_thread(active_brain.warmup_stt)
        return {
            "warmed": True,
            "device": info[0] if info else app_settings.whisper_device,
            "compute_type": info[1] if info else app_settings.whisper_compute_type,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
        }

    @app.get("/api/config")
    async def get_config() -> dict[str, Any]:
        active_brain = _get_brain()
        return {
            **runtime_config,
            "active_model": _active_model(),
            "openrouter_configured": openrouter_key_present or active_brain._custom_llm,
            "recommended_openrouter_models": list(RECOMMENDED_OPENROUTER_FREE_MODELS),
            "tts_available": active_brain.tts is not None,
            "fish_tts_model": app_settings.fish_tts_model,
            "fish_reference_id": app_settings.fish_reference_id,
            "whisper_model": app_settings.whisper_model,
            "sample_rate": app_settings.fish_stream_sample_rate,
        }

    @app.patch("/api/config")
    async def update_config(payload: ConfigUpdateRequest) -> dict[str, Any]:
        active_brain = _get_brain()
        updates = payload.model_dump(exclude_none=True)
        if "voice_enabled" in updates and updates["voice_enabled"] and active_brain.tts is None:
            raise HTTPException(
                status_code=400,
                detail="Cannot enable voice output: FISH_API_KEY is not configured.",
            )
        if (
            updates.get("llm_provider") == "openrouter"
            and not openrouter_key_present
            and not active_brain._custom_llm
        ):
            raise HTTPException(
                status_code=400,
                detail="Cannot switch to OpenRouter: OPENROUTER_API_KEY is not set in .env.",
            )
        if "openrouter_model" in updates:
            updates["openrouter_model"] = str(updates["openrouter_model"]).strip()
        runtime_config.update(updates)
        return await get_config()

    @app.get("/api/threads")
    async def list_threads() -> dict[str, Any]:
        active_brain = _get_brain()
        threads = await asyncio.to_thread(active_brain.list_threads)
        return {"threads": [asdict(t) for t in threads]}

    @app.post("/api/threads")
    async def create_thread(payload: CreateThreadRequest | None = None) -> dict[str, Any]:
        active_brain = _get_brain()
        title = payload.title if payload else None
        summary = await asyncio.to_thread(active_brain.create_thread, title)
        return asdict(summary)

    @app.patch("/api/threads/{thread_id}")
    async def rename_thread(thread_id: str, payload: RenameThreadRequest) -> dict[str, Any]:
        active_brain = _get_brain()
        summary = await asyncio.to_thread(active_brain.rename_thread, thread_id, payload.title)
        return asdict(summary)

    @app.delete("/api/threads/{thread_id}")
    async def delete_thread(thread_id: str) -> dict[str, Any]:
        active_brain = _get_brain()
        deleted = await asyncio.to_thread(active_brain.delete_thread, thread_id)
        for key in [k for k in message_meta_cache if k[0] == thread_id]:
            message_meta_cache.pop(key, None)
        return {"deleted": deleted, "thread_id": thread_id}

    @app.get("/api/threads/{thread_id}/messages")
    async def get_thread_messages(thread_id: str) -> dict[str, Any]:
        active_brain = _get_brain()
        history = await asyncio.to_thread(active_brain.get_history, thread_id)
        summary = await asyncio.to_thread(active_brain.get_thread_summary, thread_id)

        messages: list[dict[str, Any]] = []
        for idx, msg in enumerate(history):
            raw_content = _extract_text_content(msg.content)
            is_ai = msg.type == "ai"
            tts_text = raw_content if is_ai else ""
            plain_text = strip_fish_tags(raw_content) if is_ai else raw_content
            emotion = _extract_leading_emotion(raw_content) if is_ai else None
            cached_meta = message_meta_cache.get((thread_id, idx), {})
            audio_id = cached_meta.get("audio_id")
            if audio_id and audio_cache.get(audio_id) is None:
                audio_id = None

            messages.append(
                {
                    "id": f"{thread_id}:{idx}",
                    "role": "assistant" if is_ai else "user",
                    "plain_text": plain_text,
                    "tts_text": tts_text,
                    "emotion_tag": cached_meta.get("emotion_tag") or emotion,
                    "audio_id": audio_id,
                    "audio_url": f"/api/audio/{audio_id}" if audio_id else None,
                    "audio_duration": cached_meta.get("audio_duration"),
                    "timings": cached_meta.get("timings"),
                }
            )

        return {
            "thread": asdict(summary),
            "messages": messages,
        }

    @app.get("/api/audio/{audio_id}")
    async def get_audio(
        audio_id: str,
        format: Literal["wav", "mp3"] | None = Query(default=None),
        download: bool = Query(default=False),
    ) -> Response:
        cached = audio_cache.get(audio_id)
        if cached is None:
            raise HTTPException(status_code=404, detail="Audio clip expired or not found.")

        raw_bytes, src_fmt = cached
        target_fmt = format or src_fmt
        out_bytes, media_type = await asyncio.to_thread(
            _encode_audio_format, raw_bytes, src_fmt, target_fmt
        )
        headers: dict[str, str] = {"Cache-Control": "private, max-age=3600"}
        if download:
            headers["Content-Disposition"] = (
                f'attachment; filename="adel_mesh_tamam_{audio_id}.{target_fmt}"'
            )
        return Response(content=out_bytes, media_type=media_type, headers=headers)

    @app.post("/api/tts/synthesize")
    async def synthesize_replay(payload: SynthesizeReplayRequest) -> dict[str, Any]:
        active_brain = _get_brain()
        if active_brain.tts is None:
            raise HTTPException(
                status_code=400,
                detail="Fish Audio TTS is not configured (check FISH_API_KEY in .env).",
            )
        tagged = sanitize_for_fish_audio(payload.text, default_tag="friendly")
        if not tagged:
            raise HTTPException(status_code=400, detail="Text is empty after sanitization.")

        speed = payload.speed if payload.speed is not None else runtime_config["tts_speed"]
        try:
            result = await asyncio.to_thread(
                active_brain.tts.synthesize,
                tagged,
                model=app_settings.fish_tts_model,
                reference_id=app_settings.fish_reference_id,
                speed=speed,
            )
        except FishTTSError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        audio_id = audio_cache.put(result.audio_bytes, result.audio_format)
        return {
            "audio_id": audio_id,
            "audio_url": f"/api/audio/{audio_id}",
            "audio_format": result.audio_format,
            "audio_duration": result.duration_seconds,
        }

    @app.websocket("/ws/chat")
    async def ws_chat(websocket: WebSocket) -> None:
        await websocket.accept()
        active_brain = _get_brain()
        loop = asyncio.get_running_loop()

        out_queue: asyncio.Queue[tuple[str, Any] | None] = asyncio.Queue()
        active_task: asyncio.Task[None] | None = None
        active_cancel: threading.Event | None = None

        voice_session: dict[str, Any] | None = None
        voice_buffer = bytearray()

        async def _sender_loop() -> None:
            try:
                while True:
                    item = await out_queue.get()
                    if item is None:
                        break
                    kind, data = item
                    if kind == "json":
                        await websocket.send_json(data)
                    elif kind == "bytes":
                        await websocket.send_bytes(data)
            except Exception:  # noqa: BLE001
                pass

        sender_task = asyncio.create_task(_sender_loop())

        def _enqueue_json(payload: dict[str, Any]) -> None:
            loop.call_soon_threadsafe(out_queue.put_nowait, ("json", payload))

        def _enqueue_bytes(data: bytes) -> None:
            loop.call_soon_threadsafe(out_queue.put_nowait, ("bytes", data))

        async def _cancel_active_turn() -> None:
            nonlocal active_task, active_cancel
            if active_cancel is not None:
                active_cancel.set()
            if active_task is not None and not active_task.done():
                try:
                    await asyncio.wait_for(asyncio.shield(active_task), timeout=2.0)
                except Exception:  # noqa: BLE001
                    pass
            active_task = None
            active_cancel = None

        def _run_turn_blocking(
            *,
            mode: Literal["text", "voice"],
            thread_id: str,
            text: str = "",
            audio_bytes_in: bytes = b"",
            sample_rate_in: int = 16000,
            voice_on: bool = True,
            language: str | None = None,
            speed: float | None = None,
            llm_provider: str | None = None,
            llm_model: str | None = None,
            cancel_event: threading.Event,
        ) -> None:
            turn_t0 = time.monotonic()
            audio_started = False
            pcm_carry = b""

            def _on_transcript(transcript: str, detected_lang: str | None, stt_sec: float) -> None:
                _enqueue_json(
                    {
                        "type": "transcript",
                        "thread_id": thread_id,
                        "text": transcript,
                        "language": detected_lang,
                        "stt_seconds": round(stt_sec, 3),
                    }
                )
                _enqueue_json({"type": "status", "stage": "thinking"})

            def _on_emotion(tag: str) -> None:
                _enqueue_json({"type": "emotion", "tag": tag})

            def _on_token(piece: str) -> None:
                _enqueue_json({"type": "token", "text": piece})

            def _on_audio_chunk(chunk: bytes) -> None:
                nonlocal audio_started, pcm_carry
                if not chunk or cancel_event.is_set():
                    return
                if not audio_started:
                    audio_started = True
                    _enqueue_json({"type": "status", "stage": "speaking"})
                    _enqueue_json(
                        {
                            "type": "audio_start",
                            "sample_rate": app_settings.fish_stream_sample_rate,
                            "channels": 1,
                            "encoding": "pcm_s16le",
                        }
                    )
                # Ensure every binary frame has even byte count (16-bit int16 sample alignment)
                combined = pcm_carry + chunk
                usable = len(combined) - (len(combined) % 2)
                pcm_carry = combined[usable:]
                if usable > 0:
                    _enqueue_bytes(combined[:usable])

            try:
                with brain_lock:
                    if mode == "voice":
                        _enqueue_json({"type": "status", "stage": "transcribing"})
                        reply: BrainReply = active_brain.chat_voice_stream(
                            audio_bytes_in,
                            sample_rate=sample_rate_in,
                            thread_id=thread_id,
                            synthesize_voice=voice_on,
                            play_to_speakers=False,
                            on_transcript=_on_transcript,
                            on_token=_on_token,
                            on_audio_chunk=_on_audio_chunk,
                            on_emotion=_on_emotion,
                            language=language,
                            speed=speed,
                            llm_provider=llm_provider,
                            llm_model=llm_model,
                            cancel_event=cancel_event,
                        )
                    else:
                        _enqueue_json({"type": "status", "stage": "thinking"})
                        reply = active_brain.chat_stream_voice(
                            text,
                            thread_id=thread_id,
                            synthesize_voice=voice_on,
                            play_to_speakers=False,
                            on_token=_on_token,
                            on_audio_chunk=_on_audio_chunk,
                            on_emotion=_on_emotion,
                            language=language,
                            speed=speed,
                            llm_provider=llm_provider,
                            llm_model=llm_model,
                            cancel_event=cancel_event,
                        )

                if audio_started:
                    _enqueue_json({"type": "audio_end"})

                if reply.stt_error:
                    _enqueue_json({"type": "error", "message": reply.stt_error, "stage": "stt"})
                    _enqueue_json({"type": "status", "stage": "idle"})
                    return

                audio_id: str | None = None
                if reply.audio_bytes and reply.audio_format:
                    audio_id = audio_cache.put(reply.audio_bytes, reply.audio_format)

                total_elapsed = time.monotonic() - turn_t0
                timings = {
                    "stt_seconds": round(reply.stt_seconds, 3) if reply.stt_seconds is not None else None,
                    "ttft_seconds": round(reply.ttft_seconds, 3) if reply.ttft_seconds is not None else None,
                    "ttfa_seconds": round(reply.ttfa_seconds, 3) if reply.ttfa_seconds is not None else None,
                    "total_seconds": round(total_elapsed, 3),
                }

                # Attach audio_id + timings to the latest assistant message index in this thread
                history_len = len(active_brain.get_history(thread_id))
                if history_len > 0:
                    message_meta_cache[(thread_id, history_len - 1)] = {
                        "audio_id": audio_id,
                        "audio_duration": reply.audio_duration,
                        "emotion_tag": reply.emotion_tag,
                        "timings": timings,
                    }

                summary = active_brain.get_thread_summary(thread_id)
                _enqueue_json(
                    {
                        "type": "done",
                        "thread_id": thread_id,
                        "thread_title": summary.title,
                        "message_count": summary.message_count,
                        "user_text": reply.user_text,
                        "detected_language": reply.detected_language,
                        "plain_text": reply.plain_text,
                        "tts_text": reply.tts_text,
                        "emotion_tag": reply.emotion_tag,
                        "audio_id": audio_id,
                        "audio_url": f"/api/audio/{audio_id}" if audio_id else None,
                        "audio_duration": (
                            round(reply.audio_duration, 2)
                            if reply.audio_duration is not None
                            else None
                        ),
                        "llm_provider": reply.llm_provider,
                        "llm_model": reply.llm_model,
                        "timings": timings,
                        "tts_error": reply.tts_error,
                        "cancelled": cancel_event.is_set(),
                    }
                )
                _enqueue_json({"type": "status", "stage": "idle"})
            except Exception as exc:  # noqa: BLE001
                if audio_started:
                    _enqueue_json({"type": "audio_end"})
                _enqueue_json({"type": "error", "message": str(exc)})
                _enqueue_json({"type": "status", "stage": "idle"})

        try:
            while True:
                incoming = await websocket.receive()
                if incoming["type"] == "websocket.disconnect":
                    break

                if incoming.get("bytes") is not None:
                    chunk = incoming["bytes"]
                    if voice_session is not None:
                        if len(voice_buffer) + len(chunk) <= MAX_UPLOAD_AUDIO_BYTES:
                            voice_buffer.extend(chunk)
                        else:
                            await out_queue.put(
                                ("json", {"type": "error", "message": "Audio recording exceeds 20 MB limit."})
                            )
                            voice_session = None
                            voice_buffer.clear()
                    continue

                raw_text = incoming.get("text")
                if not raw_text:
                    continue

                try:
                    import json

                    msg = json.loads(raw_text)
                except Exception:  # noqa: BLE001
                    await out_queue.put(("json", {"type": "error", "message": "Invalid JSON message."}))
                    continue

                msg_type = msg.get("type")
                if msg_type == "ping":
                    await out_queue.put(("json", {"type": "pong"}))
                    continue

                if msg_type == "cancel":
                    voice_session = None
                    voice_buffer.clear()
                    await _cancel_active_turn()
                    await out_queue.put(("json", {"type": "cancelled"}))
                    await out_queue.put(("json", {"type": "status", "stage": "idle"}))
                    continue

                if msg_type == "text":
                    user_text = str(msg.get("text", "")).strip()
                    if not user_text:
                        continue
                    await _cancel_active_turn()

                    tid = str(msg.get("thread_id") or app_settings.default_thread_id)
                    voice_on = bool(
                        msg.get("voice")
                        if msg.get("voice") is not None
                        else runtime_config["voice_enabled"]
                    )
                    lang = msg.get("language") or runtime_config["language"]
                    speed_val = (
                        float(msg["speed"])
                        if msg.get("speed") is not None
                        else float(runtime_config["tts_speed"])
                    )
                    prov = msg.get("llm_provider") or str(runtime_config["llm_provider"])
                    mod = msg.get("llm_model") or (
                        str(runtime_config["openrouter_model"])
                        if prov == "openrouter"
                        else str(runtime_config["ollama_model"])
                    )
                    cancel_ev = threading.Event()
                    active_cancel = cancel_ev
                    active_task = asyncio.create_task(
                        asyncio.to_thread(
                            _run_turn_blocking,
                            mode="text",
                            thread_id=tid,
                            text=user_text,
                            voice_on=voice_on,
                            language=lang,
                            speed=speed_val,
                            llm_provider=prov,
                            llm_model=mod,
                            cancel_event=cancel_ev,
                        )
                    )
                    continue

                if msg_type == "voice_start":
                    await _cancel_active_turn()
                    voice_buffer.clear()
                    prov = msg.get("llm_provider") or str(runtime_config["llm_provider"])
                    mod = msg.get("llm_model") or (
                        str(runtime_config["openrouter_model"])
                        if prov == "openrouter"
                        else str(runtime_config["ollama_model"])
                    )
                    voice_session = {
                        "thread_id": str(msg.get("thread_id") or app_settings.default_thread_id),
                        "voice": bool(
                            msg.get("voice")
                            if msg.get("voice") is not None
                            else runtime_config["voice_enabled"]
                        ),
                        "language": msg.get("language") or runtime_config["language"],
                        "speed": (
                            float(msg["speed"])
                            if msg.get("speed") is not None
                            else float(runtime_config["tts_speed"])
                        ),
                        "sample_rate": int(msg.get("sample_rate") or 16000),
                        "llm_provider": prov,
                        "llm_model": mod,
                    }
                    continue

                if msg_type == "voice_end":
                    if voice_session is None:
                        continue
                    meta = voice_session
                    audio_payload = bytes(voice_buffer)
                    voice_session = None
                    voice_buffer.clear()

                    if not audio_payload:
                        await out_queue.put(
                            ("json", {"type": "error", "message": "Empty voice recording received."})
                        )
                        continue

                    cancel_ev = threading.Event()
                    active_cancel = cancel_ev
                    active_task = asyncio.create_task(
                        asyncio.to_thread(
                            _run_turn_blocking,
                            mode="voice",
                            thread_id=meta["thread_id"],
                            audio_bytes_in=audio_payload,
                            sample_rate_in=meta["sample_rate"],
                            voice_on=meta["voice"],
                            language=meta["language"],
                            speed=meta["speed"],
                            llm_provider=meta["llm_provider"],
                            llm_model=meta["llm_model"],
                            cancel_event=cancel_ev,
                        )
                    )
                    continue

        except WebSocketDisconnect:
            pass
        finally:
            if active_cancel is not None:
                active_cancel.set()
            if active_task is not None and not active_task.done():
                active_task.cancel()
            await out_queue.put(None)
            try:
                await asyncio.wait_for(sender_task, timeout=2.0)
            except Exception:  # noqa: BLE001
                sender_task.cancel()

    return app


def main(
    argv: list[str] | None = None,
    *,
    default_provider: LLMProvider | None = None,
) -> None:
    """Launch the Adel Mesh Tamam FastAPI + WebSocket web studio."""
    parser = argparse.ArgumentParser(
        prog="al-zaeem-web",
        description="Adel Mesh Tamam — FastAPI + WebSocket real-time voice studio server.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--provider",
        choices=("ollama", "openrouter"),
        default=None,
        help="Default LLM provider ('ollama' local or 'openrouter' free cloud).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional override model ID for the selected LLM provider.",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable Uvicorn auto-reload for frontend/backend development.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    provider: LLMProvider = args.provider or default_provider or settings.llm_provider
    active_model = args.model or (
        settings.openrouter_model if provider == "openrouter" else settings.ollama_model
    )
    print(
        f"\n  Adel Mesh Tamam Voice Studio -> http://{args.host}:{args.port}"
        f"\n  Brain: {provider} ({active_model})\n"
    )
    if args.reload:
        uvicorn.run(
            "al_zaeem_ai.server:create_app",
            factory=True,
            host=args.host,
            port=args.port,
            reload=True,
        )
    else:
        uvicorn.run(
            create_app(
                settings=settings,
                default_provider=provider,
                default_model=args.model,
            ),
            host=args.host,
            port=args.port,
        )


def main_openrouter(argv: list[str] | None = None) -> None:
    """Launch the Adel Mesh Tamam Web Studio using the OpenRouter free-model flow."""
    main(argv, default_provider="openrouter")


if __name__ == "__main__":
    main()
