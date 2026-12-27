"""Application configuration for Al-Zaeem AI (Phase 1)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_LLM_PROVIDER = "ollama"
DEFAULT_OLLAMA_MODEL = "qwen3.5:4b"
DEFAULT_OPENROUTER_MODEL = "nvidia/nemotron-3.5-lightning:free"
DEFAULT_OPENROUTER_FALLBACK_MODELS = "google/gemma-4-26b-a4b-it:free,openrouter/free"
DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
DEFAULT_FISH_TTS_MODEL = "s3-pro-free"
DEFAULT_FISH_REFERENCE_ID = "58eea55e4c9d4a539e0e9e59fdff298a"
DEFAULT_WHISPER_MODEL = "small"
DEFAULT_WHISPER_ARABIC_PROMPT = "محادثة صوتية باللهجة المصرية مع الزعيم."

RECOMMENDED_OPENROUTER_FREE_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "nvidia/nemotron-3.5-lightning:free",
        "label": "NVIDIA Nemotron 3.5 Lightning (Free · Fastest)",
    },
    {
        "id": "openrouter/free",
        "label": "OpenRouter Free Auto-Router (Free)",
    },
    {
        "id": "google/gemma-4-26b-a4b-it:free",
        "label": "Google Gemma 4 26B A4B MoE (Free)",
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "label": "Google Gemma 4 31B (Free)",
    },
)


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Assistant persona
    assistant_name: str = Field(default="Al-Zaeem", description="Assistant display name.")
    default_language: str = Field(
        default="auto",
        description=(
            "Spoken reply language ('auto' replies in English for English input and "
            "Egyptian Arabic for Arabic input; or force 'English' / 'Egyptian Arabic')."
        ),
    )

    # Brain provider selection ("ollama" local or "openrouter" free cloud)
    llm_provider: Literal["ollama", "openrouter"] = Field(
        default=DEFAULT_LLM_PROVIDER,
        description="Active LLM backend: 'ollama' (local) or 'openrouter' (cloud free models).",
    )

    # Ollama brain configuration
    ollama_model: str = Field(
        default=DEFAULT_OLLAMA_MODEL,
        description="Local Ollama model name for the Al-Zaeem brain.",
    )
    ollama_base_url: str = Field(
        default="http://localhost:11434",
        description="Ollama HTTP API base URL.",
    )
    ollama_temperature: float = Field(
        default=0.6,
        ge=0.0,
        le=2.0,
        description="Sampling temperature (balanced for natural speech & reliable tags).",
    )
    ollama_top_k: int = Field(
        default=20,
        ge=1,
        description="Top-k sampling parameter recommended for Qwen 3.5.",
    )
    ollama_repeat_penalty: float = Field(
        default=1.1,
        ge=1.0,
        description="Repeat penalty to prevent repetitive phrasing.",
    )
    ollama_num_ctx: int = Field(
        default=4096,
        ge=1024,
        description="Clamped context window so Qwen 3.5 4B stays fast on 4 GB GPUs.",
    )
    ollama_num_predict: int = Field(
        default=128,
        ge=32,
        description="Maximum tokens generated per spoken turn (kept tight for short, fast voice replies).",
    )
    ollama_reasoning: bool | Literal["low", "medium", "high"] | None = Field(
        default=False,
        description=(
            "Controls Ollama thinking mode. False disables <think> on Qwen 3.5 for "
            "lowest voice latency; set to true/low/medium/high to enable reasoning."
        ),
    )
    ollama_keep_alive: str = Field(
        default="10m",
        description="How long Ollama keeps the model loaded in memory.",
    )

    # OpenRouter cloud brain configuration (free tier flow)
    openrouter_api_key: SecretStr | None = Field(
        default=None,
        description="OpenRouter API key for the cloud free-model LLM flow.",
    )
    openrouter_model: str = Field(
        default=DEFAULT_OPENROUTER_MODEL,
        description="Primary free OpenRouter model ID (e.g. nvidia/nemotron-3.5-lightning:free).",
    )
    openrouter_fallback_models: str = Field(
        default=DEFAULT_OPENROUTER_FALLBACK_MODELS,
        description="Comma-separated OpenRouter fallback model IDs used on upstream 429/errors.",
    )
    openrouter_base_url: str = Field(
        default=DEFAULT_OPENROUTER_BASE_URL,
        description="OpenRouter OpenAI-compatible API base URL.",
    )
    openrouter_temperature: float = Field(
        default=0.6,
        ge=0.0,
        le=2.0,
        description="Sampling temperature for OpenRouter responses.",
    )
    openrouter_max_tokens: int = Field(
        default=160,
        ge=32,
        description="Maximum tokens generated per spoken turn via OpenRouter.",
    )
    openrouter_reasoning: bool = Field(
        default=False,
        description="Keep False for lowest voice latency (disables reasoning tokens where supported).",
    )
    openrouter_site_url: str = Field(
        default="http://localhost:8000",
        description="Optional HTTP-Referer header sent to OpenRouter.",
    )
    openrouter_app_name: str = Field(
        default="Adel Mesh Tamam",
        description="Optional X-Title header sent to OpenRouter.",
    )

    # LangGraph conversation memory
    memory_db_path: Path = Field(
        default=Path(".data/al_zaeem_memory.db"),
        description="SQLite database path for LangGraph conversation checkpoints.",
    )
    max_history_messages: int = Field(
        default=16,
        ge=2,
        description="Maximum recent conversation messages sent to the LLM per turn.",
    )
    default_thread_id: str = Field(
        default="default",
        description="Default conversation thread identifier.",
    )

    # Fish Audio TTS configuration
    fish_api_key: SecretStr | None = Field(
        default=None,
        description="Fish Audio API key for TTS synthesis.",
    )
    fish_tts_model: str = Field(
        default=DEFAULT_FISH_TTS_MODEL,
        description="Fish Audio TTS model identifier (free developer tier: s3-pro-free).",
    )
    fish_reference_id: str | None = Field(
        default=DEFAULT_FISH_REFERENCE_ID,
        description="Fish Audio voice model/reference ID for TTS synthesis.",
    )
    fish_audio_format: Literal["mp3", "wav", "pcm", "opus"] = Field(
        default="mp3",
        description="Output audio format for batch Fish Audio synthesis (mp3 or wav).",
    )
    fish_stream_sample_rate: int = Field(
        default=24000,
        ge=8000,
        description="Sample rate (Hz) used for real-time PCM streaming playback.",
    )
    stream_audio: bool = Field(
        default=True,
        description="Stream LLM tokens directly into Fish Audio PCM playback for ~1s TTFA.",
    )
    fish_tts_latency: Literal["low", "normal", "balanced"] = Field(
        default="low",
        description="Fish Audio latency/quality tradeoff mode ('low' for snappiest replies).",
    )
    fish_tts_speed: float = Field(
        default=1.0,
        ge=0.5,
        le=2.0,
        description="Speech speed multiplier for Fish Audio TTS.",
    )
    fish_tts_normalize: bool = Field(
        default=True,
        description="Enable Fish Audio S3 Pro context-aware text normalization.",
    )
    voice_enabled: bool = Field(
        default=True,
        description="Enable Fish Audio voice synthesis by default.",
    )
    auto_play_audio: bool = Field(
        default=True,
        description="Automatically play synthesized voice replies on local speakers.",
    )
    save_audio_dir: Path | None = Field(
        default=None,
        description="Optional directory to automatically save every synthesized reply.",
    )

    # Local Speech-to-Text (`faster-whisper`) & microphone capture
    whisper_model: str = Field(
        default=DEFAULT_WHISPER_MODEL,
        description=(
            "Local faster-whisper model size or path (e.g. 'small', 'medium', 'turbo'). "
            "'small' fits comfortably alongside Ollama on 4 GB GPUs."
        ),
    )
    whisper_device: Literal["auto", "cuda", "cpu"] = Field(
        default="auto",
        description="Inference device for faster-whisper ('auto' tries CUDA then falls back to CPU).",
    )
    whisper_compute_type: str = Field(
        default="auto",
        description="CTranslate2 compute type ('auto' picks int8_float16 on CUDA, int8 on CPU).",
    )
    whisper_language: str | None = Field(
        default=None,
        description=(
            "Expected spoken input language ('auto'/None detects both English and Arabic; "
            "or force 'ar' / 'en')."
        ),
    )
    whisper_initial_prompt: str | None = Field(
        default=None,
        description=(
            "Optional context prompt for Whisper. When unset, Egyptian Arabic biasing "
            "is applied automatically if whisper_language is 'ar' and omitted in auto mode."
        ),
    )
    whisper_beam_size: int = Field(
        default=5,
        ge=1,
        description="Beam search width for faster-whisper decoding.",
    )
    whisper_vad_filter: bool = Field(
        default=True,
        description="Enable built-in Silero VAD filtering inside faster-whisper.",
    )
    mic_sample_rate: int = Field(
        default=16000,
        ge=8000,
        description="Microphone recording sample rate in Hz (16000 Hz optimal for Whisper).",
    )
    mic_silence_threshold: float = Field(
        default=0.015,
        gt=0.0,
        description="Minimum RMS energy threshold for hands-free voice activity detection.",
    )
    mic_silence_duration: float = Field(
        default=1.2,
        gt=0.2,
        description="Seconds of trailing silence before hands-free recording stops.",
    )
    mic_max_seconds: float = Field(
        default=45.0,
        gt=2.0,
        description="Maximum length of a single voice turn in seconds.",
    )

    @field_validator("llm_provider", mode="before")
    @classmethod
    def _parse_llm_provider(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_LLM_PROVIDER
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("ollama_model", mode="before")
    @classmethod
    def _default_blank_ollama_model(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_OLLAMA_MODEL
        return value.strip() if isinstance(value, str) else value

    @field_validator("openrouter_model", mode="before")
    @classmethod
    def _default_blank_openrouter_model(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_OPENROUTER_MODEL
        return value.strip() if isinstance(value, str) else value

    @property
    def openrouter_fallback_list(self) -> tuple[str, ...]:
        """Parse comma-separated fallback OpenRouter model IDs."""
        if not self.openrouter_fallback_models:
            return ()
        return tuple(
            item.strip()
            for item in self.openrouter_fallback_models.split(",")
            if item.strip()
        )

    @property
    def active_llm_model(self) -> str:
        """Return the model name for the currently configured `llm_provider`."""
        return (
            self.openrouter_model
            if self.llm_provider == "openrouter"
            else self.ollama_model
        )

    @field_validator("fish_tts_model", mode="before")
    @classmethod
    def _default_blank_fish_model(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_FISH_TTS_MODEL
        return value.strip() if isinstance(value, str) else value

    @field_validator("fish_reference_id", mode="before")
    @classmethod
    def _default_blank_fish_reference_id(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_FISH_REFERENCE_ID
        return value.strip() if isinstance(value, str) else value

    @field_validator("whisper_model", mode="before")
    @classmethod
    def _default_blank_whisper_model(cls, value: object) -> object:
        if value is None or (isinstance(value, str) and not value.strip()):
            return DEFAULT_WHISPER_MODEL
        return value.strip() if isinstance(value, str) else value

    @field_validator("whisper_language", mode="before")
    @classmethod
    def _parse_whisper_language(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped or stripped.lower() in {"auto", "none", "null"}:
                return None
            return stripped
        return value

    @field_validator("whisper_initial_prompt", mode="before")
    @classmethod
    def _parse_whisper_initial_prompt(cls, value: object) -> object:
        if value is None:
            return None
        if isinstance(value, str):
            stripped = value.strip()
            return stripped or None
        return value

    @field_validator("ollama_reasoning", mode="before")
    @classmethod
    def _parse_reasoning(cls, value: object) -> object:
        if isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"", "none", "null", "auto"}:
                return None
            if lowered in {"false", "0", "no", "off"}:
                return False
            if lowered in {"true", "1", "yes", "on"}:
                return True
            if lowered in {"low", "medium", "high"}:
                return lowered
        return value


def get_settings() -> Settings:
    """Load and return application settings."""
    return Settings()
