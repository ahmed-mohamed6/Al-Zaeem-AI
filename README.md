# Al-Zaeem AI

A lightweight, fast, completely free **Text-to-Voice & Voice-to-Voice** AI assistant built on:
- **Brain (2 Free Flows):**
  - **Local Ollama (Offline):** `qwen3.5:4b` via Ollama (non-thinking mode for fast local replies)
  - **OpenRouter Cloud (Free Tier):** `nvidia/nemotron-3.5-lightning:free` with automatic fallback (`google/gemma-4-26b-a4b-it:free` -> `openrouter/free`) for even faster TTFT & TTFA with zero local GPU load
- **Speech-to-Text (Local STT, Free & Offline):** `faster-whisper` (`small`, automatic CUDA -> CPU `int8` fallback, bilingual auto-detection)
- **Orchestration & Memory:** LangChain (`langchain-ollama`) + LangGraph (`StateGraph` + `SqliteSaver`)
- **Voice (Free Tier, Streaming PCM):** Fish Audio `s3-pro-free` (`$0.00 / M UTF-8 bytes`, `latency="low"`, WebSocket 24 kHz PCM streaming for ~1.1–1.3s Time-to-First-Audio) with voice reference ID `58eea55e4c9d4a539e0e9e59fdff298a`
- **Bilingual Short Replies:** Automatically replies in short, crisp **English** (for English input) or **Egyptian Arabic** (for Arabic input) — 1–2 spoken sentences for snappy latency.
- **Speaker Playback & Mic Capture:** Real-time streaming PCM playback via `sounddevice.RawOutputStream` (plus WAV/MP3 capture for `/replay` and `/save`) and Push-to-Talk / Hands-Free microphone recording.

## Architecture

```text
Mic Audio (Push-to-Talk / Hands-Free / --audio-file)
  -> [LangGraph: transcribe_speech (faster-whisper)]
  -> [LangGraph: brain (qwen3.5:4b + per-turn language prompt)]
  -> [prepare_tts / StreamingFishSanitizer (Fish Audio s3-pro-free sanitizer)]
  -> [synthesize_speech / WebSocket PCM stream (Fish Audio s3-pro-free)]
  -> Local Speaker Playback
```

## Quick Start

1. Ensure Ollama is running with `qwen3.5:4b` installed (`ollama list`).
2. Configure `.env` (see `.env.example`):
   ```env
   OLLAMA_MODEL=qwen3.5:4b
   OLLAMA_REASONING=false
   OLLAMA_NUM_CTX=4096
   FISH_API_KEY=your_fish_audio_api_key
   FISH_TTS_MODEL=s3-pro-free
   FISH_REFERENCE_ID=58eea55e4c9d4a539e0e9e59fdff298a
   WHISPER_MODEL=small
   WHISPER_LANGUAGE=auto
   ```
3. Launch the **Adel Mesh Tamam** Web Studio (FastAPI + WebSocket real-time streaming UI with animated talking avatar):
   ```bash
   # OpenRouter Free Cloud Flow (no local GPU needed)
   uv run al-zaeem-web-openrouter

   # Local Ollama Flow
   uv run al-zaeem-web
   # Open http://127.0.0.1:8000 (you can also switch between OpenRouter & Ollama live in Settings)
   ```
4. Or launch the interactive terminal CLI:
   ```bash
   # OpenRouter Free Cloud Flow
   uv run al-zaeem-openrouter

   # Local Ollama Flow
   uv run al-zaeem-ai
   ```
   Interactive commands: `/talk`, `/voice`, `/replay`, `/save [path]`, `/tts`, `/new`, `/history`, `/prompt`, `/help`, `/exit`.
5. Useful CLI options:
   ```bash
   # Single-turn English or Arabic text-to-voice
   uv run al-zaeem-ai "Give me a quick tip to stay focused."
   uv run al-zaeem-ai "إزيك يا زعيم؟"

   # Voice-to-Voice modes (Push-to-Talk, Hands-Free, or recorded audio file)
   uv run al-zaeem-ai --voice-chat
   uv run al-zaeem-ai --hands-free
   uv run al-zaeem-ai --audio-file clip.wav

   # Text-only mode (skip Fish Audio API)
   uv run al-zaeem-ai --no-voice

   # Save synthesized audio without speaker playback
   uv run al-zaeem-ai --no-play --save-audio reply.mp3 "Hello!"
   ```

## Docker

Run the full **Adel Mesh Tamam** Web Studio (FastAPI + WebSocket + animated talking UI + Whisper STT) inside Docker:

```bash
# 1. Build & start (uses OpenRouter free cloud flow by default, reads .env at runtime)
docker compose up -d --build
# Open http://localhost:8000

# View logs / stop
docker compose logs -f
docker compose down
```

### Running with Ollama in Docker

- **Option A — Use your host's existing Ollama:** ensure Ollama listens on `0.0.0.0:11434` (`OLLAMA_HOST=0.0.0.0`), then switch to **Ollama** in the UI Settings drawer (or start with `LLM_PROVIDER=ollama docker compose up -d`).
- **Option B — Fully containerized Ollama sidecar:**
  ```bash
  DOCKER_OLLAMA_BASE_URL=http://ollama:11434 LLM_PROVIDER=ollama docker compose --profile ollama up -d
  docker exec -it adel-ollama ollama pull qwen3.5:4b
  ```

Persistent volumes:
- `./.data:/app/.data` preserves SQLite conversation history (`.data/al_zaeem_memory.db`).
- `whisper_cache:/cache/huggingface` caches the `faster-whisper` model across rebuilds.

## Tests

```bash
uv run pytest
```
