"""LangChain LLM factories and health checks for Ollama (local) and OpenRouter (free cloud)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI

from al_zaeem_ai.config import Settings

LLMProvider = Literal["ollama", "openrouter"]


@dataclass(frozen=True)
class OllamaHealth:
    """Result of checking local Ollama availability and installed models."""

    reachable: bool
    model_installed: bool
    installed_models: tuple[str, ...] = ()
    error: str | None = None


@dataclass(frozen=True)
class OpenRouterHealth:
    """Result of checking OpenRouter API reachability and API key validity."""

    reachable: bool
    api_key_configured: bool
    key_valid: bool
    model: str
    error: str | None = None


def build_ollama_chat_model(
    settings: Settings,
    *,
    model: str | None = None,
) -> ChatOllama:
    """Create a configured `ChatOllama` instance for the local Ollama brain.

    Note:
        When `settings.ollama_reasoning` is `None`, Ollama uses the model's
        native renderer behavior without overriding the `think` parameter.
    """
    kwargs: dict[str, object] = {
        "model": model or settings.ollama_model,
        "base_url": settings.ollama_base_url,
        "temperature": settings.ollama_temperature,
        "top_k": settings.ollama_top_k,
        "repeat_penalty": settings.ollama_repeat_penalty,
        "num_ctx": settings.ollama_num_ctx,
        "num_predict": settings.ollama_num_predict,
        "keep_alive": settings.ollama_keep_alive,
    }
    if settings.ollama_reasoning is not None:
        kwargs["reasoning"] = settings.ollama_reasoning

    return ChatOllama(**kwargs)


def build_openrouter_chat_model(
    settings: Settings,
    *,
    model: str | None = None,
) -> ChatOpenAI:
    """Create a configured OpenRouter `ChatOpenAI` instance using free models."""
    api_key = (
        settings.openrouter_api_key.get_secret_value().strip()
        if settings.openrouter_api_key
        else ""
    )
    if not api_key:
        raise ValueError(
            "OPENROUTER_API_KEY is not set. Add your OpenRouter API key to .env."
        )

    target_model = (model or settings.openrouter_model).strip()
    extra_body: dict[str, object] = {}

    # Build deduplicated fallback list so upstream free-tier 429s auto-route cleanly
    route_models: list[str] = [target_model]
    for fb in settings.openrouter_fallback_list:
        if fb not in route_models:
            route_models.append(fb)
    if len(route_models) > 1:
        extra_body["models"] = route_models

    if not settings.openrouter_reasoning:
        extra_body["reasoning"] = {"enabled": False}

    headers: dict[str, str] = {}
    if settings.openrouter_site_url:
        headers["HTTP-Referer"] = settings.openrouter_site_url
    if settings.openrouter_app_name:
        headers["X-Title"] = settings.openrouter_app_name

    return ChatOpenAI(
        model=target_model,
        api_key=api_key,
        base_url=settings.openrouter_base_url.rstrip("/"),
        temperature=settings.openrouter_temperature,
        max_tokens=settings.openrouter_max_tokens,
        timeout=25.0,
        max_retries=1,
        default_headers=headers or None,
        extra_body=extra_body or None,
    )


def build_chat_model(
    settings: Settings,
    *,
    provider: LLMProvider | None = None,
    model: str | None = None,
) -> BaseChatModel:
    """Create the configured chat model for either `ollama` or `openrouter`."""
    selected = (provider or settings.llm_provider).strip().lower()
    if selected == "openrouter":
        return build_openrouter_chat_model(settings, model=model)
    return build_ollama_chat_model(settings, model=model)


def check_ollama_health(settings: Settings, timeout: float = 3.0) -> OllamaHealth:
    """Verify that the Ollama server is reachable and has the configured model."""
    tags_url = f"{settings.ollama_base_url.rstrip('/')}/api/tags"
    try:
        response = httpx.get(tags_url, timeout=timeout)
        response.raise_for_status()
        payload = response.json()
    except Exception as exc:  # noqa: BLE001
        return OllamaHealth(
            reachable=False,
            model_installed=False,
            error=f"Cannot reach Ollama at {settings.ollama_base_url}: {exc}",
        )

    models = tuple(
        item["name"]
        for item in payload.get("models", [])
        if isinstance(item, dict) and "name" in item
    )

    target = settings.ollama_model
    installed = target in models or f"{target}:latest" in models
    return OllamaHealth(
        reachable=True,
        model_installed=installed,
        installed_models=models,
        error=None
        if installed
        else (
            f"Model '{target}' is not installed in Ollama. "
            f"Installed models: {', '.join(models) or 'none'}."
        ),
    )


def check_openrouter_health(
    settings: Settings,
    timeout: float = 4.0,
    *,
    model: str | None = None,
) -> OpenRouterHealth:
    """Verify OpenRouter API reachability and API key validity without spending tokens."""
    target_model = (model or settings.openrouter_model).strip()
    api_key = (
        settings.openrouter_api_key.get_secret_value().strip()
        if settings.openrouter_api_key
        else ""
    )
    if not api_key:
        return OpenRouterHealth(
            reachable=False,
            api_key_configured=False,
            key_valid=False,
            model=target_model,
            error="OPENROUTER_API_KEY is not set in .env.",
        )

    key_url = f"{settings.openrouter_base_url.rstrip('/')}/key"
    try:
        response = httpx.get(
            key_url,
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
        )
        if response.status_code == 401:
            return OpenRouterHealth(
                reachable=True,
                api_key_configured=True,
                key_valid=False,
                model=target_model,
                error="OpenRouter API key was rejected (401 Unauthorized).",
            )
        response.raise_for_status()
    except Exception as exc:  # noqa: BLE001
        return OpenRouterHealth(
            reachable=False,
            api_key_configured=True,
            key_valid=False,
            model=target_model,
            error=f"Cannot reach OpenRouter at {settings.openrouter_base_url}: {exc}",
        )

    return OpenRouterHealth(
        reachable=True,
        api_key_configured=True,
        key_valid=True,
        model=target_model,
        error=None,
    )
