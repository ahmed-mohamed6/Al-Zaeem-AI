"""Tests for the OpenRouter free-model LLM flow (config, builder, health, CLI & Web API)."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_openai import ChatOpenAI

import al_zaeem_ai.llm as llm_mod
from al_zaeem_ai.config import (
    DEFAULT_OPENROUTER_BASE_URL,
    DEFAULT_OPENROUTER_MODEL,
    Settings,
)
from al_zaeem_ai.graph import AlZaeemBrain
from al_zaeem_ai.llm import (
    build_chat_model,
    build_openrouter_chat_model,
    check_openrouter_health,
)
from al_zaeem_ai.server import create_app


def test_openrouter_settings_defaults_and_fallback_parsing(monkeypatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "OPENROUTER")
    monkeypatch.setenv("OPENROUTER_MODEL", "")
    settings = Settings(
        _env_file=None,
        openrouter_fallback_models="google/gemma-4-26b-a4b-it:free, openrouter/free , ",
    )
    assert settings.llm_provider == "openrouter"
    assert settings.openrouter_model == DEFAULT_OPENROUTER_MODEL
    assert settings.active_llm_model == DEFAULT_OPENROUTER_MODEL
    assert settings.openrouter_fallback_list == (
        "google/gemma-4-26b-a4b-it:free",
        "openrouter/free",
    )


def test_build_openrouter_chat_model_configures_fallbacks_and_reasoning() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test-key",
        openrouter_model="nvidia/nemotron-3.5-lightning:free",
        openrouter_fallback_models="google/gemma-4-26b-a4b-it:free,openrouter/free",
        openrouter_reasoning=False,
    )
    model = build_chat_model(settings)
    assert isinstance(model, ChatOpenAI)
    assert model.model_name == "nvidia/nemotron-3.5-lightning:free"
    assert model.openai_api_base == DEFAULT_OPENROUTER_BASE_URL
    assert model.extra_body is not None
    assert model.extra_body["models"] == [
        "nvidia/nemotron-3.5-lightning:free",
        "google/gemma-4-26b-a4b-it:free",
        "openrouter/free",
    ]
    assert model.extra_body["reasoning"] == {"enabled": False}


def test_build_openrouter_chat_model_requires_api_key() -> None:
    settings = Settings(_env_file=None, llm_provider="openrouter", openrouter_api_key=None)
    with pytest.raises(ValueError, match="OPENROUTER_API_KEY"):
        build_openrouter_chat_model(settings)


def test_check_openrouter_health_handles_missing_valid_and_401(monkeypatch) -> None:
    # 1. Missing API key
    s_missing = Settings(_env_file=None, openrouter_api_key=None)
    h_missing = check_openrouter_health(s_missing)
    assert not h_missing.api_key_configured
    assert not h_missing.key_valid

    # 2. Valid key (HTTP 200)
    class _OkResp:
        status_code = 200

        def raise_for_status(self) -> None:
            return None

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _OkResp())
    s_ok = Settings(_env_file=None, openrouter_api_key="sk-or-valid")
    h_ok = check_openrouter_health(s_ok)
    assert h_ok.reachable is True
    assert h_ok.key_valid is True
    assert h_ok.error is None

    # 3. Invalid key (HTTP 401)
    class _UnauthResp:
        status_code = 401

        def raise_for_status(self) -> None:
            raise httpx.HTTPStatusError("401", request=None, response=None)  # type: ignore[arg-type]

    monkeypatch.setattr(httpx, "get", lambda *a, **kw: _UnauthResp())
    h_401 = check_openrouter_health(s_ok)
    assert h_401.reachable is True
    assert h_401.key_valid is False
    assert "401" in (h_401.error or "")


class _StubLLM(BaseChatModel):
    tag: str

    @property
    def _llm_type(self) -> str:
        return f"stub-{self.tag}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(content=f"[friendly] Reply from {self.tag}."))]
        )

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        yield ChatGenerationChunk(message=AIMessageChunk(content="[friendly] "))
        yield ChatGenerationChunk(message=AIMessageChunk(content=f"Reply from {self.tag}."))


class _DummyStreamingTTS:
    def __init__(self) -> None:
        self.pcm = (np.zeros(1200, dtype="<i2")).tobytes()

    def stream_websocket_pcm(
        self,
        text_chunks: Iterable[str],
        *,
        model: str | None = None,
        reference_id: str | None = None,
        sample_rate: int | None = None,
        speed: float | None = None,
    ) -> Iterator[bytes]:
        _ = "".join(text_chunks)
        yield self.pcm


def test_dynamic_provider_switching_in_brain_and_web_api(monkeypatch, tmp_path: Path) -> None:
    def _fake_build(settings: Settings, *, provider: str | None = None, model: str | None = None):
        chosen = provider or settings.llm_provider
        return _StubLLM(tag=f"{chosen}:{model or 'default'}")

    monkeypatch.setattr("al_zaeem_ai.graph.build_chat_model", _fake_build)
    monkeypatch.setattr(
        llm_mod,
        "check_openrouter_health",
        lambda s, timeout=4.0, model=None: llm_mod.OpenRouterHealth(
            reachable=True,
            api_key_configured=True,
            key_valid=True,
            model=model or s.openrouter_model,
        ),
    )

    settings = Settings(
        _env_file=None,
        memory_db_path=tmp_path / "or_web.db",
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="nvidia/nemotron-3.5-lightning:free",
    )
    brain = AlZaeemBrain(
        settings=settings,
        llm_provider="openrouter",
        tts=_DummyStreamingTTS(),
        enable_voice=True,
        persist_memory=True,
    )
    app = create_app(brain=brain, settings=settings, default_provider="openrouter")
    client = TestClient(app)

    with brain:
        cfg = client.get("/api/config").json()
        assert cfg["llm_provider"] == "openrouter"
        assert cfg["openrouter_model"] == "nvidia/nemotron-3.5-lightning:free"

        # Turn 1 via OpenRouter WebSocket
        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json({"type": "text", "thread_id": "switch-t", "text": "Hi!", "voice": True})
            done_or = None
            while True:
                raw = ws.receive()
                if raw.get("bytes") is not None:
                    continue
                ev = json.loads(raw["text"])
                if ev["type"] == "done":
                    done_or = ev
                if ev["type"] == "status" and ev["stage"] == "idle":
                    break

        assert done_or is not None
        assert done_or["llm_provider"] == "openrouter"
        assert "openrouter:nvidia/nemotron-3.5-lightning:free" in done_or["plain_text"]

        # Switch live via PATCH /api/config to Ollama and verify next turn uses Ollama on same thread
        patched = client.patch("/api/config", json={"llm_provider": "ollama"}).json()
        assert patched["llm_provider"] == "ollama"

        with client.websocket_connect("/ws/chat") as ws:
            ws.send_json({"type": "text", "thread_id": "switch-t", "text": "Again!", "voice": False})
            done_ol = None
            while True:
                raw = ws.receive()
                if raw.get("bytes") is not None:
                    continue
                ev = json.loads(raw["text"])
                if ev["type"] == "done":
                    done_ol = ev
                if ev["type"] == "status" and ev["stage"] == "idle":
                    break

        assert done_ol is not None
        assert done_ol["llm_provider"] == "ollama"
        assert "ollama:" in done_ol["plain_text"]
        # Both turns persisted cleanly in the exact same SQLite conversation thread!
        assert len(brain.get_history("switch-t")) == 4
