"""LangGraph stateful voice-to-voice & text-to-voice workflow for Al-Zaeem AI.

Full Voice-to-Voice Graph Topology:
    START --(audio input)--> transcribe_speech (faster-whisper) --(text ok)--> brain
          \\--(text input)-----------------------------------------------------> brain
                                                                                  |
                                                                                  v
                                                                             prepare_tts
                                                                                  |
                                                                +--(voice on)-----+--(voice off)--> END
                                                                v
                                                        synthesize_speech (Fish Audio s3-pro-free)
                                                                |
                                                                v
                                                               END
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

import numpy as np
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from al_zaeem_ai.audio import AudioPlaybackError, PCMStreamPlayer, save_audio
from al_zaeem_ai.config import Settings, get_settings
from al_zaeem_ai.llm import LLMProvider, build_chat_model
from al_zaeem_ai.prompts import build_system_prompt, detect_reply_language
from al_zaeem_ai.stt import (
    WHISPER_TARGET_SAMPLE_RATE,
    FasterWhisperSTT,
    SpeechTranscriber,
    STTError,
)
from al_zaeem_ai.tts import FishAudioTTS, FishTTSError, TTSSynthesizer
from al_zaeem_ai.tts_sanitizer import (
    StreamingFishSanitizer,
    sanitize_for_fish_audio,
    strip_fish_tags,
)

InputAudioPayload = tuple[np.ndarray | bytes | Path, int]


class AssistantState(TypedDict, total=False):
    """Lightweight serializable state carried through each LangGraph turn.

    Raw input/output audio payloads are kept out of SQLite checkpoints via in-memory
    side buffers so conversation persistence stays fast and compact.
    """

    messages: Annotated[list[AnyMessage], add_messages]
    has_input_audio: bool
    user_text: str
    detected_language: str | None
    language_override: str | None
    llm_provider_override: str | None
    llm_model_override: str | None
    stt_error: str | None
    raw_response: str
    tts_text: str
    plain_text: str
    tts_model: str
    tts_reference_id: str | None
    synthesize_voice: bool
    audio_format: str | None
    audio_duration: float | None
    audio_path: str | None
    tts_error: str | None


@dataclass(frozen=True)
class ThreadSummary:
    """Metadata summary for a persisted or active conversation thread."""

    thread_id: str
    title: str
    message_count: int
    last_message: str
    updated_at: str


_FIRST_TAG_RE = re.compile(r"\[([^\]]{1,48})\]")


def _extract_leading_emotion(text: str) -> str | None:
    match = _FIRST_TAG_RE.search(text or "")
    if not match:
        return None
    return match.group(1).strip().lower() or None


@dataclass(frozen=True)
class BrainReply:
    """Structured voice-to-voice result returned by `AlZaeemBrain`."""

    tts_text: str
    plain_text: str
    raw_response: str
    tts_model: str
    tts_reference_id: str | None
    thread_id: str
    user_text: str = ""
    detected_language: str | None = None
    stt_error: str | None = None
    audio_bytes: bytes | None = None
    audio_format: str | None = None
    audio_duration: float | None = None
    audio_path: Path | None = None
    tts_error: str | None = None
    ttft_seconds: float | None = None
    ttfa_seconds: float | None = None
    stt_seconds: float | None = None
    emotion_tag: str | None = None
    llm_provider: str | None = None
    llm_model: str | None = None


def _extract_text_content(content: Any) -> str:
    """Normalize LangChain message content (str or list of content blocks) to str."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "".join(parts)
    return str(content)


def build_brain_graph(
    llm: BaseChatModel,
    settings: Settings,
    checkpointer: BaseCheckpointSaver | None = None,
    system_prompt: str | None = None,
    stt: SpeechTranscriber | None = None,
    tts: TTSSynthesizer | None = None,
    input_audio_buffer: dict[str, InputAudioPayload] | None = None,
    output_audio_buffer: dict[str, bytes] | None = None,
    save_audio_dir: Path | None = None,
    llm_resolver: Callable[[str | None, str | None], BaseChatModel] | None = None,
):
    """Build and compile the LangGraph conversation workflow."""
    in_buf = input_audio_buffer if input_audio_buffer is not None else {}
    out_buf = output_audio_buffer if output_audio_buffer is not None else {}

    def route_entry(
        state: AssistantState,
    ) -> Literal["transcribe_speech", "brain"]:
        if state.get("has_input_audio", False):
            return "transcribe_speech"
        return "brain"

    def transcribe_speech_node(
        state: AssistantState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = str(
            config.get("configurable", {}).get("thread_id", settings.default_thread_id)
        )
        payload = in_buf.pop(thread_id, None)

        if stt is None:
            return {
                "has_input_audio": False,
                "user_text": "",
                "stt_error": "Speech-to-text backend is not configured.",
            }
        if payload is None:
            return {
                "has_input_audio": False,
                "user_text": "",
                "stt_error": "No microphone audio found for transcription.",
            }

        audio_data, sample_rate = payload
        try:
            result = stt.transcribe(audio_data, sample_rate=sample_rate)
        except STTError as exc:
            return {
                "has_input_audio": False,
                "user_text": "",
                "stt_error": str(exc),
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "has_input_audio": False,
                "user_text": "",
                "stt_error": f"Unexpected STT failure: {exc}",
            }

        transcript = result.text.strip()
        if not transcript:
            return {
                "has_input_audio": False,
                "user_text": "",
                "detected_language": result.language,
                "stt_error": "No speech detected. Try speaking a bit closer to the mic.",
            }

        return {
            "messages": [HumanMessage(content=transcript)],
            "has_input_audio": False,
            "user_text": transcript,
            "detected_language": result.language,
            "stt_error": None,
        }

    def route_after_transcribe(
        state: AssistantState,
    ) -> Literal["brain", "__end__"]:
        if state.get("stt_error") or not state.get("user_text", "").strip():
            return END
        return "brain"

    def _system_message_for_turn(
        messages: list[AnyMessage],
        language_override: str | None = None,
    ) -> SystemMessage:
        if system_prompt is not None:
            return SystemMessage(content=system_prompt)
        latest_user_text = ""
        for msg in reversed(messages):
            if getattr(msg, "type", None) == "human":
                latest_user_text = _extract_text_content(msg.content)
                break
        configured_lang = language_override or settings.default_language
        turn_lang = detect_reply_language(latest_user_text, configured_lang)
        return SystemMessage(
            content=build_system_prompt(
                assistant_name=settings.assistant_name,
                language=turn_lang,
                fish_tts_model=settings.fish_tts_model,
                fish_reference_id=settings.fish_reference_id,
            )
        )

    def brain_node(state: AssistantState) -> dict[str, Any]:
        recent_messages = list(state.get("messages", []))[-settings.max_history_messages :]
        model_input = [
            _system_message_for_turn(recent_messages, state.get("language_override")),
            *recent_messages,
        ]
        active_llm = (
            llm_resolver(
                state.get("llm_provider_override"),
                state.get("llm_model_override"),
            )
            if llm_resolver is not None
            else llm
        )
        response = active_llm.invoke(model_input)

        raw_text = _extract_text_content(response.content)
        clean_for_history = sanitize_for_fish_audio(raw_text, default_tag="friendly")

        # Keep sanitized assistant output in conversation history so future turns
        # reinforce clean Fish Audio formatting and never echo leaked reasoning.
        stored_message = AIMessage(
            content=clean_for_history,
            id=getattr(response, "id", None),
            response_metadata=getattr(response, "response_metadata", {}),
        )
        return {
            "messages": [stored_message],
            "raw_response": raw_text,
            "audio_format": None,
            "audio_duration": None,
            "audio_path": None,
            "tts_error": None,
        }

    def prepare_tts_node(state: AssistantState) -> dict[str, Any]:
        tts_text = sanitize_for_fish_audio(
            state.get("raw_response", ""),
            default_tag="friendly",
        )
        plain_text = strip_fish_tags(tts_text)
        return {
            "tts_text": tts_text,
            "plain_text": plain_text,
            "tts_model": settings.fish_tts_model,
            "tts_reference_id": settings.fish_reference_id,
        }

    def route_after_prepare(
        state: AssistantState,
    ) -> Literal["synthesize_speech", "__end__"]:
        if state.get("synthesize_voice", False) and state.get("tts_text"):
            return "synthesize_speech"
        return END

    def synthesize_speech_node(
        state: AssistantState,
        config: RunnableConfig,
    ) -> dict[str, Any]:
        thread_id = str(
            config.get("configurable", {}).get("thread_id", settings.default_thread_id)
        )
        out_buf.pop(thread_id, None)

        if tts is None:
            return {
                "tts_error": (
                    "Voice synthesis requested, but Fish Audio TTS is not configured "
                    "(check FISH_API_KEY in .env)."
                ),
            }

        try:
            result = tts.synthesize(
                state.get("tts_text", ""),
                model=state.get("tts_model", settings.fish_tts_model),
                reference_id=state.get("tts_reference_id", settings.fish_reference_id),
            )
        except FishTTSError as exc:
            return {"tts_error": str(exc)}
        except Exception as exc:  # noqa: BLE001
            return {"tts_error": f"Unexpected TTS failure: {exc}"}

        out_buf[thread_id] = result.audio_bytes

        saved_path: str | None = None
        if save_audio_dir is not None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
            safe_tid = "".join(c if c.isalnum() or c in "-_" else "_" for c in thread_id)
            out_file = save_audio_dir / f"{safe_tid}_{stamp}.{result.audio_format}"
            save_audio(result.audio_bytes, out_file)
            saved_path = str(out_file)

        return {
            "audio_format": result.audio_format,
            "audio_duration": result.duration_seconds,
            "audio_path": saved_path,
            "tts_error": None,
        }

    builder = StateGraph(AssistantState)
    builder.add_node("transcribe_speech", transcribe_speech_node)
    builder.add_node("brain", brain_node)
    builder.add_node("prepare_tts", prepare_tts_node)
    builder.add_node("synthesize_speech", synthesize_speech_node)

    builder.add_conditional_edges(
        START,
        route_entry,
        {"transcribe_speech": "transcribe_speech", "brain": "brain"},
    )
    builder.add_conditional_edges(
        "transcribe_speech",
        route_after_transcribe,
        {"brain": "brain", END: END},
    )
    builder.add_edge("brain", "prepare_tts")
    builder.add_conditional_edges(
        "prepare_tts",
        route_after_prepare,
        {"synthesize_speech": "synthesize_speech", END: END},
    )
    builder.add_edge("synthesize_speech", END)

    return builder.compile(checkpointer=checkpointer)


class AlZaeemBrain:
    """High-level facade managing `faster-whisper` STT, Ollama LLM, LangGraph, and Fish Audio TTS."""

    def __init__(
        self,
        settings: Settings | None = None,
        llm: BaseChatModel | None = None,
        *,
        llm_provider: LLMProvider | None = None,
        llm_model: str | None = None,
        stt: SpeechTranscriber | None = None,
        tts: TTSSynthesizer | None = None,
        enable_voice: bool | None = None,
        persist_memory: bool = True,
        checkpointer: BaseCheckpointSaver | None = None,
        system_prompt: str | None = None,
        save_audio_dir: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_provider: LLMProvider = llm_provider or self.settings.llm_provider
        self.llm_model: str = llm_model or (
            self.settings.openrouter_model
            if self.llm_provider == "openrouter"
            else self.settings.ollama_model
        )
        self._custom_llm = llm is not None
        self._llm_cache: dict[tuple[str, str], BaseChatModel] = {}
        self.llm = llm or self.resolve_llm(self.llm_provider, self.llm_model)
        self.stt: SpeechTranscriber = stt or FasterWhisperSTT(self.settings)
        self.voice_enabled = (
            self.settings.voice_enabled if enable_voice is None else enable_voice
        )
        self.save_audio_dir = (
            save_audio_dir if save_audio_dir is not None else self.settings.save_audio_dir
        )

        if tts is not None:
            self.tts: TTSSynthesizer | None = tts
        elif (
            self.settings.fish_api_key
            and self.settings.fish_api_key.get_secret_value().strip()
        ):
            self.tts = FishAudioTTS(self.settings)
        else:
            self.tts = None

        self.system_prompt = system_prompt or build_system_prompt(
            assistant_name=self.settings.assistant_name,
            language=self.settings.default_language,
            fish_tts_model=self.settings.fish_tts_model,
            fish_reference_id=self.settings.fish_reference_id,
        )

        self._input_audio_buffer: dict[str, InputAudioPayload] = {}
        self._output_audio_buffer: dict[str, bytes] = {}
        self._thread_meta_mem: dict[str, tuple[str, str]] = {}
        self._meta_lock = threading.RLock()
        self._sqlite_conn: sqlite3.Connection | None = None
        if checkpointer is not None:
            self.checkpointer = checkpointer
        elif persist_memory:
            db_path = self.settings.memory_db_path
            db_path.parent.mkdir(parents=True, exist_ok=True)
            self._sqlite_conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self.checkpointer = SqliteSaver(self._sqlite_conn)
            self.checkpointer.setup()
            self._init_thread_meta_table()
        else:
            self.checkpointer = InMemorySaver()

        self.graph = build_brain_graph(
            llm=self.llm,
            settings=self.settings,
            checkpointer=self.checkpointer,
            system_prompt=system_prompt,
            stt=self.stt,
            tts=self.tts,
            input_audio_buffer=self._input_audio_buffer,
            output_audio_buffer=self._output_audio_buffer,
            save_audio_dir=self.save_audio_dir,
            llm_resolver=self.resolve_llm,
        )

    def resolve_llm(
        self,
        provider: str | None = None,
        model: str | None = None,
    ) -> BaseChatModel:
        """Return the chat model for `(provider, model)` with caching (respects injected test LLMs)."""
        if self._custom_llm:
            return self.llm
        chosen_provider: LLMProvider = (
            "openrouter"
            if (provider or self.llm_provider).strip().lower() == "openrouter"
            else "ollama"
        )
        default_model = (
            self.settings.openrouter_model
            if chosen_provider == "openrouter"
            else self.settings.ollama_model
        )
        chosen_model = (model or (self.llm_model if chosen_provider == self.llm_provider else default_model)).strip()
        cache_key = (chosen_provider, chosen_model)
        cached = self._llm_cache.get(cache_key)
        if cached is None:
            cached = build_chat_model(
                self.settings,
                provider=chosen_provider,
                model=chosen_model,
            )
            self._llm_cache[cache_key] = cached
        return cached

    def _config(self, thread_id: str | None = None) -> dict[str, Any]:
        return {
            "configurable": {
                "thread_id": thread_id or self.settings.default_thread_id,
            }
        }

    def warmup_stt(self) -> tuple[str, str] | None:
        """Preload the local `faster-whisper` model if supported by the STT backend."""
        warmup_fn = getattr(self.stt, "warmup", None)
        if callable(warmup_fn):
            return warmup_fn()
        return None

    def _reply_from_state(
        self,
        result: dict[str, Any],
        thread_id: str,
        *,
        include_audio: bool,
    ) -> BrainReply:
        raw_path = result.get("audio_path")
        return BrainReply(
            tts_text=result.get("tts_text", ""),
            plain_text=result.get("plain_text", ""),
            raw_response=result.get("raw_response", ""),
            tts_model=result.get("tts_model", self.settings.fish_tts_model),
            tts_reference_id=result.get(
                "tts_reference_id", self.settings.fish_reference_id
            ),
            thread_id=thread_id,
            user_text=result.get("user_text", ""),
            detected_language=result.get("detected_language"),
            stt_error=result.get("stt_error"),
            audio_bytes=self._output_audio_buffer.get(thread_id) if include_audio else None,
            audio_format=result.get("audio_format"),
            audio_duration=result.get("audio_duration"),
            audio_path=Path(raw_path) if raw_path else None,
            tts_error=result.get("tts_error"),
        )

    def chat(
        self,
        user_text: str,
        thread_id: str | None = None,
        *,
        synthesize_voice: bool | None = None,
    ) -> BrainReply:
        """Run a full text-to-voice turn through LangGraph."""
        tid = thread_id or self.settings.default_thread_id
        should_speak = self.voice_enabled if synthesize_voice is None else synthesize_voice
        self._input_audio_buffer.pop(tid, None)
        self._output_audio_buffer.pop(tid, None)

        result = self.graph.invoke(
            {
                "messages": [HumanMessage(content=user_text)],
                "has_input_audio": False,
                "user_text": user_text,
                "detected_language": None,
                "stt_error": None,
                "synthesize_voice": should_speak,
            },
            config=self._config(tid),
        )
        return self._reply_from_state(result, tid, include_audio=should_speak)

    def chat_voice(
        self,
        audio: np.ndarray | bytes | Path,
        *,
        sample_rate: int = WHISPER_TARGET_SAMPLE_RATE,
        thread_id: str | None = None,
        synthesize_voice: bool | None = None,
    ) -> BrainReply:
        """Run a full voice-to-voice turn (faster-whisper -> Ollama -> Fish Audio)."""
        tid = thread_id or self.settings.default_thread_id
        should_speak = self.voice_enabled if synthesize_voice is None else synthesize_voice
        self._input_audio_buffer[tid] = (audio, sample_rate)
        self._output_audio_buffer.pop(tid, None)

        result = self.graph.invoke(
            {
                "has_input_audio": True,
                "user_text": "",
                "detected_language": None,
                "stt_error": None,
                "raw_response": "",
                "tts_text": "",
                "plain_text": "",
                "audio_format": None,
                "audio_duration": None,
                "audio_path": None,
                "tts_error": None,
                "synthesize_voice": should_speak,
            },
            config=self._config(tid),
        )
        include_audio = should_speak and not result.get("stt_error")
        return self._reply_from_state(result, tid, include_audio=include_audio)

    def _init_thread_meta_table(self) -> None:
        if self._sqlite_conn is None:
            return
        with self._meta_lock:
            self._sqlite_conn.execute(
                """
                CREATE TABLE IF NOT EXISTS thread_meta (
                    thread_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._sqlite_conn.commit()

    @staticmethod
    def _now_iso() -> str:
        return datetime.now(timezone.utc).isoformat()

    @staticmethod
    def _derive_title(text: str, fallback: str = "New Conversation") -> str:
        clean = " ".join((text or "").strip().split())
        if not clean:
            return fallback
        if len(clean) <= 44:
            return clean
        return clean[:43].rstrip() + "…"

    def touch_thread(
        self,
        thread_id: str,
        *,
        suggested_title: str | None = None,
        force_title: str | None = None,
    ) -> str:
        """Create or update thread metadata timestamp (and title if unset or forced)."""
        now = self._now_iso()
        with self._meta_lock:
            existing_title: str | None = None
            if self._sqlite_conn is not None:
                row = self._sqlite_conn.execute(
                    "SELECT title FROM thread_meta WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row:
                    existing_title = str(row[0])
            elif thread_id in self._thread_meta_mem:
                existing_title = self._thread_meta_mem[thread_id][0]

            if force_title is not None and force_title.strip():
                title = force_title.strip()[:80]
            elif existing_title and existing_title not in {"New Conversation", thread_id}:
                title = existing_title
            elif suggested_title and suggested_title.strip():
                title = self._derive_title(suggested_title)
            elif existing_title:
                title = existing_title
            else:
                title = "Main Session" if thread_id == "default" else "New Conversation"

            if self._sqlite_conn is not None:
                self._sqlite_conn.execute(
                    """
                    INSERT INTO thread_meta (thread_id, title, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(thread_id) DO UPDATE SET
                        title = excluded.title,
                        updated_at = excluded.updated_at
                    """,
                    (thread_id, title, now),
                )
                self._sqlite_conn.commit()
            else:
                self._thread_meta_mem[thread_id] = (title, now)
            return title

    def create_thread(
        self,
        title: str | None = None,
        thread_id: str | None = None,
    ) -> ThreadSummary:
        """Register a brand-new conversation thread."""
        tid = thread_id or f"thread-{uuid.uuid4().hex[:8]}"
        resolved_title = self.touch_thread(
            tid,
            force_title=(title or "New Conversation"),
        )
        return self.get_thread_summary(tid, fallback_title=resolved_title)

    def rename_thread(self, thread_id: str, title: str) -> ThreadSummary:
        """Rename an existing conversation thread."""
        resolved_title = self.touch_thread(thread_id, force_title=title)
        return self.get_thread_summary(thread_id, fallback_title=resolved_title)

    def delete_thread(self, thread_id: str) -> bool:
        """Delete a conversation thread from checkpoints and metadata."""
        existed = False
        self._input_audio_buffer.pop(thread_id, None)
        self._output_audio_buffer.pop(thread_id, None)

        with self._meta_lock:
            if self._sqlite_conn is not None:
                for table in ("checkpoints", "writes", "thread_meta"):
                    try:
                        cur = self._sqlite_conn.execute(
                            f"DELETE FROM {table} WHERE thread_id = ?",
                            (thread_id,),
                        )
                        if cur.rowcount and cur.rowcount > 0:
                            existed = True
                    except sqlite3.OperationalError:
                        continue
                self._sqlite_conn.commit()
            else:
                if thread_id in self._thread_meta_mem:
                    del self._thread_meta_mem[thread_id]
                    existed = True
                storage = getattr(self.checkpointer, "storage", None)
                if isinstance(storage, dict) and thread_id in storage:
                    del storage[thread_id]
                    existed = True
                writes = getattr(self.checkpointer, "writes", None)
                if isinstance(writes, dict):
                    keys = [k for k in writes if isinstance(k, tuple) and k and k[0] == thread_id]
                    for k in keys:
                        del writes[k]
                        existed = True
        return existed

    def get_thread_summary(
        self,
        thread_id: str,
        *,
        fallback_title: str | None = None,
    ) -> ThreadSummary:
        """Build a `ThreadSummary` for one thread."""
        title = fallback_title
        updated_at = self._now_iso()
        with self._meta_lock:
            if self._sqlite_conn is not None:
                row = self._sqlite_conn.execute(
                    "SELECT title, updated_at FROM thread_meta WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row:
                    title, updated_at = str(row[0]), str(row[1])
            elif thread_id in self._thread_meta_mem:
                title, updated_at = self._thread_meta_mem[thread_id]

        history = self.get_history(thread_id)
        if not title:
            first_human = next(
                (_extract_text_content(m.content) for m in history if m.type == "human"),
                "",
            )
            title = (
                self._derive_title(first_human)
                if first_human
                else ("Main Session" if thread_id == "default" else thread_id)
            )
        last_preview = ""
        if history:
            raw_last = _extract_text_content(history[-1].content)
            last_preview = strip_fish_tags(raw_last) if history[-1].type == "ai" else raw_last
            last_preview = " ".join(last_preview.split())[:100]

        return ThreadSummary(
            thread_id=thread_id,
            title=title,
            message_count=len(history),
            last_message=last_preview,
            updated_at=updated_at,
        )

    def list_threads(self) -> list[ThreadSummary]:
        """Return all known conversation threads sorted by most recently updated."""
        thread_ids: set[str] = set()
        meta_map: dict[str, tuple[str, str]] = {}

        with self._meta_lock:
            if self._sqlite_conn is not None:
                try:
                    for tid, title, updated_at in self._sqlite_conn.execute(
                        "SELECT thread_id, title, updated_at FROM thread_meta"
                    ).fetchall():
                        tid_s = str(tid)
                        thread_ids.add(tid_s)
                        meta_map[tid_s] = (str(title), str(updated_at))
                except sqlite3.OperationalError:
                    pass
                try:
                    for (tid,) in self._sqlite_conn.execute(
                        "SELECT DISTINCT thread_id FROM checkpoints"
                    ).fetchall():
                        thread_ids.add(str(tid))
                except sqlite3.OperationalError:
                    pass
            else:
                for tid, val in self._thread_meta_mem.items():
                    thread_ids.add(tid)
                    meta_map[tid] = val
                storage = getattr(self.checkpointer, "storage", None)
                if isinstance(storage, dict):
                    for tid in storage.keys():
                        thread_ids.add(str(tid))

        summaries: list[ThreadSummary] = []
        for tid in thread_ids:
            title_opt = meta_map[tid][0] if tid in meta_map else None
            summary = self.get_thread_summary(tid, fallback_title=title_opt)
            if tid in meta_map:
                summary = ThreadSummary(
                    thread_id=summary.thread_id,
                    title=meta_map[tid][0],
                    message_count=summary.message_count,
                    last_message=summary.last_message,
                    updated_at=meta_map[tid][1],
                )
            summaries.append(summary)

        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return summaries

    def stream_tokens(
        self,
        user_text: str,
        thread_id: str | None = None,
        *,
        synthesize_voice: bool = False,
        language: str | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
    ) -> Iterator[str]:
        """Stream token deltas from the `brain` node while persisting checkpoint state."""
        tid = thread_id or self.settings.default_thread_id
        for chunk, metadata in self.graph.stream(
            {
                "messages": [HumanMessage(content=user_text)],
                "has_input_audio": False,
                "user_text": user_text,
                "detected_language": None,
                "language_override": language,
                "llm_provider_override": llm_provider,
                "llm_model_override": llm_model,
                "stt_error": None,
                "synthesize_voice": synthesize_voice,
            },
            config=self._config(tid),
            stream_mode="messages",
        ):
            if metadata.get("langgraph_node") != "brain":
                continue
            token = _extract_text_content(getattr(chunk, "content", ""))
            if token:
                yield token

    def chat_stream_voice(
        self,
        user_text: str,
        thread_id: str | None = None,
        *,
        synthesize_voice: bool | None = None,
        play_to_speakers: bool = True,
        on_token: Callable[[str], None] | None = None,
        on_audio_chunk: Callable[[bytes], None] | None = None,
        on_emotion: Callable[[str], None] | None = None,
        language: str | None = None,
        speed: float | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> BrainReply:
        """Ultra-low-latency streaming turn (~0.8s warm TTFT, ~1.8s warm TTFA).

        Streams tokens live from Ollama through LangGraph (persisting SQLite memory)
        and pipes sanitized Fish Audio chunks directly into WebSocket PCM streaming
        + speaker playback or custom `on_audio_chunk` callback, with safe fallback
        to HTTP PCM streaming.
        """
        tid = thread_id or self.settings.default_thread_id
        should_speak = self.voice_enabled if synthesize_voice is None else synthesize_voice
        self._input_audio_buffer.pop(tid, None)
        self._output_audio_buffer.pop(tid, None)

        t0 = time.monotonic()
        ttft: float | None = None
        ttfa: float | None = None
        raw_parts: list[str] = []
        stream_completed = False
        played_any_audio = False
        detected_emotion: str | None = None

        def _is_cancelled() -> bool:
            return bool(cancel_event is not None and cancel_event.is_set())

        def _maybe_emit_emotion(tts_piece: str) -> None:
            nonlocal detected_emotion
            if detected_emotion is None:
                tag = _extract_leading_emotion(tts_piece)
                if tag:
                    detected_emotion = tag
                    if on_emotion:
                        on_emotion(tag)

        def _filtered_token_stream() -> Iterator[str]:
            nonlocal ttft, stream_completed
            sanitizer = StreamingFishSanitizer(default_tag="friendly")
            for token in self.stream_tokens(
                user_text,
                thread_id=tid,
                synthesize_voice=False,
                language=language,
                llm_provider=llm_provider,
                llm_model=llm_model,
            ):
                if _is_cancelled():
                    return
                raw_parts.append(token)
                tts_piece, display_piece = sanitizer.feed(token)
                if display_piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    if on_token:
                        on_token(display_piece)
                if tts_piece:
                    if ttft is None:
                        ttft = time.monotonic() - t0
                    _maybe_emit_emotion(tts_piece)
                    yield tts_piece

            if _is_cancelled():
                return

            tts_tail, display_tail = sanitizer.flush()
            if display_tail:
                if ttft is None:
                    ttft = time.monotonic() - t0
                if on_token:
                    on_token(display_tail)
            if tts_tail:
                if ttft is None:
                    ttft = time.monotonic() - t0
                _maybe_emit_emotion(tts_tail)
                yield tts_tail
            stream_completed = True

        # Wrap the generator so an external SDK cannot prematurely `.close()` the
        # LangGraph stream if the WebSocket fails before exhausting all LLM tokens.
        class _NonClosingIterator:
            def __init__(self, inner: Iterator[str]) -> None:
                self._inner = inner

            def __iter__(self) -> _NonClosingIterator:
                return self

            def __next__(self) -> str:
                return next(self._inner)

        token_iter = _NonClosingIterator(_filtered_token_stream())

        def _drain_tokens() -> None:
            if not stream_completed and not _is_cancelled():
                for _ in token_iter:
                    if _is_cancelled():
                        break

        tts_error: str | None = None
        audio_bytes: bytes | None = None
        audio_format: str | None = None
        audio_duration: float | None = None
        saved_path: Path | None = None

        ws_stream_fn = getattr(self.tts, "stream_websocket_pcm", None) if self.tts else None
        http_stream_fn = getattr(self.tts, "stream_pcm", None) if self.tts else None

        tts_extra: dict[str, Any] = {}
        if speed is not None:
            tts_extra["speed"] = speed

        if not should_speak or self.tts is None:
            _drain_tokens()
            if should_speak and self.tts is None:
                tts_error = (
                    "Voice synthesis requested, but Fish Audio TTS is not configured "
                    "(check FISH_API_KEY in .env)."
                )
        elif callable(ws_stream_fn):
            sample_rate = self.settings.fish_stream_sample_rate
            try:
                with PCMStreamPlayer(
                    sample_rate=sample_rate,
                    play_to_speakers=play_to_speakers,
                ) as player:
                    for pcm_chunk in ws_stream_fn(
                        token_iter,
                        model=self.settings.fish_tts_model,
                        reference_id=self.settings.fish_reference_id,
                        sample_rate=sample_rate,
                        **tts_extra,
                    ):
                        if _is_cancelled():
                            break
                        if ttfa is None:
                            ttfa = time.monotonic() - t0
                        played_any_audio = True
                        player.write(pcm_chunk)
                        if on_audio_chunk:
                            on_audio_chunk(pcm_chunk)

                _drain_tokens()
                audio_bytes = player.to_wav_bytes() or None
                audio_format = "wav" if audio_bytes else None
                audio_duration = player.duration_seconds if audio_bytes else None
            except FishTTSError as ws_exc:
                # Always finish draining the LLM stream so text prints completely,
                # checkpoint memory persists, and fallback uses THIS turn's text.
                _drain_tokens()
                tts_error = str(ws_exc)
                current_raw = "".join(raw_parts)
                fallback_text = sanitize_for_fish_audio(current_raw, default_tag="friendly")
                if not played_any_audio and fallback_text and not _is_cancelled():
                    if callable(http_stream_fn):
                        try:
                            with PCMStreamPlayer(
                                sample_rate=sample_rate,
                                play_to_speakers=play_to_speakers,
                            ) as player:
                                for pcm_chunk in http_stream_fn(
                                    fallback_text,
                                    model=self.settings.fish_tts_model,
                                    reference_id=self.settings.fish_reference_id,
                                    sample_rate=sample_rate,
                                    **tts_extra,
                                ):
                                    if _is_cancelled():
                                        break
                                    if ttfa is None:
                                        ttfa = time.monotonic() - t0
                                    player.write(pcm_chunk)
                                    if on_audio_chunk:
                                        on_audio_chunk(pcm_chunk)
                            audio_bytes = player.to_wav_bytes() or None
                            audio_format = "wav" if audio_bytes else None
                            audio_duration = player.duration_seconds if audio_bytes else None
                            tts_error = None
                        except FishTTSError as http_exc:
                            tts_error = str(http_exc)
                        except AudioPlaybackError as pb_exc:
                            tts_error = f"Audio playback error: {pb_exc}"
            except AudioPlaybackError as pb_exc:
                _drain_tokens()
                tts_error = f"Audio playback error: {pb_exc}"
        else:
            # Fallback for non-streaming custom TTSSynthesizer backends
            _drain_tokens()
            current_raw = "".join(raw_parts)
            tts_text_val = sanitize_for_fish_audio(current_raw, default_tag="friendly")
            if tts_text_val and not _is_cancelled():
                try:
                    res = self.tts.synthesize(
                        tts_text_val,
                        model=self.settings.fish_tts_model,
                        reference_id=self.settings.fish_reference_id,
                        **tts_extra,
                    )
                    ttfa = time.monotonic() - t0
                    audio_bytes = res.audio_bytes
                    audio_format = res.audio_format
                    audio_duration = res.duration_seconds
                except FishTTSError as exc:
                    tts_error = str(exc)

        if audio_bytes:
            self._output_audio_buffer[tid] = audio_bytes
            if self.save_audio_dir is not None and audio_format:
                stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
                safe_tid = "".join(c if c.isalnum() or c in "-_" else "_" for c in tid)
                saved_path = save_audio(
                    audio_bytes,
                    self.save_audio_dir / f"{safe_tid}_{stamp}.{audio_format}",
                )

        current_raw = "".join(raw_parts)
        if stream_completed and current_raw:
            snapshot_values = self.graph.get_state(self._config(tid)).values
            raw_text = snapshot_values.get("raw_response") or current_raw
            tts_text = snapshot_values.get("tts_text") or sanitize_for_fish_audio(raw_text)
            plain_text = snapshot_values.get("plain_text") or strip_fish_tags(tts_text)
        else:
            raw_text = current_raw
            tts_text = sanitize_for_fish_audio(raw_text) if raw_text else ""
            plain_text = strip_fish_tags(tts_text) if tts_text else ""

        if user_text.strip():
            self.touch_thread(tid, suggested_title=user_text)

        eff_provider = (llm_provider or self.llm_provider).strip().lower()
        eff_model = llm_model or (
            self.settings.openrouter_model
            if eff_provider == "openrouter"
            else self.settings.ollama_model
        )

        return BrainReply(
            tts_text=tts_text,
            plain_text=plain_text,
            raw_response=raw_text,
            tts_model=self.settings.fish_tts_model,
            tts_reference_id=self.settings.fish_reference_id,
            thread_id=tid,
            user_text=user_text,
            audio_bytes=audio_bytes,
            audio_format=audio_format,
            audio_duration=audio_duration,
            audio_path=saved_path,
            tts_error=tts_error,
            ttft_seconds=ttft,
            ttfa_seconds=ttfa,
            emotion_tag=detected_emotion or _extract_leading_emotion(tts_text),
            llm_provider=eff_provider,
            llm_model=eff_model,
        )

    def chat_voice_stream(
        self,
        audio: np.ndarray | bytes | Path,
        *,
        sample_rate: int = WHISPER_TARGET_SAMPLE_RATE,
        thread_id: str | None = None,
        synthesize_voice: bool | None = None,
        play_to_speakers: bool = False,
        on_transcript: Callable[[str, str | None, float], None] | None = None,
        on_token: Callable[[str], None] | None = None,
        on_audio_chunk: Callable[[bytes], None] | None = None,
        on_emotion: Callable[[str], None] | None = None,
        language: str | None = None,
        speed: float | None = None,
        llm_provider: str | None = None,
        llm_model: str | None = None,
        cancel_event: threading.Event | None = None,
    ) -> BrainReply:
        """Low-latency streaming Voice-to-Voice (faster-whisper -> streaming LLM -> streaming PCM)."""
        tid = thread_id or self.settings.default_thread_id
        stt_lang: str | None = None
        if language:
            norm = language.strip().lower()
            if norm in {"ar", "arabic", "egyptian arabic", "ar-eg", "egyptian"}:
                stt_lang = "ar"
            elif norm in {"en", "english"}:
                stt_lang = "en"

        t_stt = time.monotonic()
        try:
            result = self.stt.transcribe(audio, sample_rate=sample_rate, language=stt_lang)
        except STTError as exc:
            return BrainReply(
                tts_text="",
                plain_text="",
                raw_response="",
                tts_model=self.settings.fish_tts_model,
                tts_reference_id=self.settings.fish_reference_id,
                thread_id=tid,
                stt_error=str(exc),
            )
        except Exception as exc:  # noqa: BLE001
            return BrainReply(
                tts_text="",
                plain_text="",
                raw_response="",
                tts_model=self.settings.fish_tts_model,
                tts_reference_id=self.settings.fish_reference_id,
                thread_id=tid,
                stt_error=f"Unexpected STT failure: {exc}",
            )

        stt_elapsed = time.monotonic() - t_stt
        transcript = result.text.strip()
        if not transcript:
            return BrainReply(
                tts_text="",
                plain_text="",
                raw_response="",
                tts_model=self.settings.fish_tts_model,
                tts_reference_id=self.settings.fish_reference_id,
                thread_id=tid,
                detected_language=result.language,
                stt_error="No speech detected. Try speaking a bit closer to the mic.",
                stt_seconds=stt_elapsed,
            )

        if on_transcript:
            on_transcript(transcript, result.language, stt_elapsed)

        if cancel_event is not None and cancel_event.is_set():
            return BrainReply(
                tts_text="",
                plain_text="",
                raw_response="",
                tts_model=self.settings.fish_tts_model,
                tts_reference_id=self.settings.fish_reference_id,
                thread_id=tid,
                user_text=transcript,
                detected_language=result.language,
                stt_seconds=stt_elapsed,
            )

        reply = self.chat_stream_voice(
            transcript,
            thread_id=tid,
            synthesize_voice=synthesize_voice,
            play_to_speakers=play_to_speakers,
            on_token=on_token,
            on_audio_chunk=on_audio_chunk,
            on_emotion=on_emotion,
            language=language,
            speed=speed,
            llm_provider=llm_provider,
            llm_model=llm_model,
            cancel_event=cancel_event,
        )
        return BrainReply(
            tts_text=reply.tts_text,
            plain_text=reply.plain_text,
            raw_response=reply.raw_response,
            tts_model=reply.tts_model,
            tts_reference_id=reply.tts_reference_id,
            thread_id=reply.thread_id,
            user_text=transcript,
            detected_language=result.language,
            stt_error=None,
            audio_bytes=reply.audio_bytes,
            audio_format=reply.audio_format,
            audio_duration=reply.audio_duration,
            audio_path=reply.audio_path,
            tts_error=reply.tts_error,
            ttft_seconds=reply.ttft_seconds,
            ttfa_seconds=reply.ttfa_seconds,
            stt_seconds=stt_elapsed,
            emotion_tag=reply.emotion_tag,
            llm_provider=reply.llm_provider,
            llm_model=reply.llm_model,
        )

    def get_latest_reply(self, thread_id: str | None = None) -> BrainReply | None:
        """Read the latest persisted reply state (and buffered audio) for a thread."""
        tid = thread_id or self.settings.default_thread_id
        snapshot = self.graph.get_state(self._config(tid))
        values = snapshot.values
        if not values or not values.get("tts_text"):
            return None
        return self._reply_from_state(values, tid, include_audio=True)

    def get_history(self, thread_id: str | None = None) -> list[AnyMessage]:
        """Return stored messages for the given thread."""
        tid = thread_id or self.settings.default_thread_id
        snapshot = self.graph.get_state(self._config(tid))
        return list(snapshot.values.get("messages", []))

    def close(self) -> None:
        """Close the underlying SQLite connection if owned by this instance."""
        if self._sqlite_conn is not None:
            self._sqlite_conn.close()
            self._sqlite_conn = None

    def __enter__(self) -> AlZaeemBrain:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
