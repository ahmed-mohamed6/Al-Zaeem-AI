"""Al-Zaeem AI — Lightweight, free Voice-to-Voice local AI assistant."""

from al_zaeem_ai.audio import (
    AudioPlaybackError,
    PCMStreamPlayer,
    decode_audio,
    get_audio_duration,
    pcm_to_wav,
    play_audio,
    save_audio,
    stop_audio,
)
from al_zaeem_ai.cli import main
from al_zaeem_ai.config import Settings, get_settings
from al_zaeem_ai.graph import (
    AlZaeemBrain,
    AssistantState,
    BrainReply,
    ThreadSummary,
    build_brain_graph,
)
from al_zaeem_ai.llm import (
    LLMProvider,
    OllamaHealth,
    OpenRouterHealth,
    build_chat_model,
    build_ollama_chat_model,
    build_openrouter_chat_model,
    check_ollama_health,
    check_openrouter_health,
)
from al_zaeem_ai.prompts import build_system_prompt, detect_reply_language
from al_zaeem_ai.recorder import (
    AudioRecordingError,
    RecordingResult,
    record_push_to_talk,
    record_until_silence,
)
from al_zaeem_ai.server import create_app
from al_zaeem_ai.stt import (
    FasterWhisperSTT,
    SpeechTranscriber,
    STTError,
    TranscriptionResult,
)
from al_zaeem_ai.tts import FishAudioTTS, FishTTSError, TTSResult, TTSSynthesizer
from al_zaeem_ai.tts_sanitizer import (
    StreamingFishSanitizer,
    sanitize_for_fish_audio,
    strip_fish_tags,
)

__all__ = [
    "AlZaeemBrain",
    "AssistantState",
    "AudioPlaybackError",
    "AudioRecordingError",
    "BrainReply",
    "FasterWhisperSTT",
    "FishAudioTTS",
    "FishTTSError",
    "LLMProvider",
    "OllamaHealth",
    "OpenRouterHealth",
    "PCMStreamPlayer",
    "RecordingResult",
    "STTError",
    "Settings",
    "SpeechTranscriber",
    "StreamingFishSanitizer",
    "TTSResult",
    "TTSSynthesizer",
    "ThreadSummary",
    "TranscriptionResult",
    "build_brain_graph",
    "build_chat_model",
    "build_ollama_chat_model",
    "build_openrouter_chat_model",
    "build_system_prompt",
    "check_ollama_health",
    "check_openrouter_health",
    "create_app",
    "decode_audio",
    "detect_reply_language",
    "get_audio_duration",
    "get_settings",
    "main",
    "pcm_to_wav",
    "play_audio",
    "record_push_to_talk",
    "record_until_silence",
    "sanitize_for_fish_audio",
    "save_audio",
    "stop_audio",
    "strip_fish_tags",
]
