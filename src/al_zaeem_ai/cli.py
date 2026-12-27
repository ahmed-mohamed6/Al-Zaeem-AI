"""Interactive Rich CLI for Al-Zaeem AI (Full Voice-to-Voice & Text-to-Voice)."""

from __future__ import annotations

import argparse
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path

import readchar
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from al_zaeem_ai.audio import AudioPlaybackError, play_audio, save_audio
from al_zaeem_ai.config import Settings, get_settings
from al_zaeem_ai.graph import AlZaeemBrain, BrainReply
from al_zaeem_ai.llm import LLMProvider, check_ollama_health, check_openrouter_health
from al_zaeem_ai.prompts import build_system_prompt
from al_zaeem_ai.recorder import (
    AudioRecordingError,
    record_push_to_talk,
    record_until_silence,
)

console = Console()


def _render_banner(
    settings: Settings,
    thread_id: str,
    *,
    mode_label: str,
    stt_info: str,
    voice_on: bool,
    fish_key_present: bool,
    llm_provider: str | None = None,
    llm_model: str | None = None,
) -> None:
    if voice_on and fish_key_present:
        voice_status = "[green]ON (live playback)[/green]"
    elif not fish_key_present:
        voice_status = "[yellow]OFF (FISH_API_KEY missing)[/yellow]"
    else:
        voice_status = "[yellow]OFF (text-only)[/yellow]"

    provider = (llm_provider or settings.llm_provider).lower()
    provider_label = "OpenRouter" if provider == "openrouter" else "Ollama"
    active_model = llm_model or (
        settings.openrouter_model if provider == "openrouter" else settings.ollama_model
    )

    body = (
        f"[bold cyan]Mode:[/bold cyan] {mode_label}\n"
        f"[bold cyan]Brain ({provider_label}):[/bold cyan] {active_model} (short replies, {settings.default_language})\n"
        f"[bold cyan]STT (faster-whisper):[/bold cyan] {settings.whisper_model} "
        f"({stt_info}, lang={settings.whisper_language or 'auto'})\n"
        f"[bold cyan]Voice (Fish Audio):[/bold cyan] [magenta]{settings.fish_tts_model}[/magenta] "
        f"| voice=[magenta]{settings.fish_reference_id or 'default'}[/magenta] | {voice_status}\n"
        f"[bold cyan]Thread ID:[/bold cyan] {thread_id}"
    )
    title_mode = "Voice-to-Voice" if "Voice-to-Voice" in mode_label else "Text-to-Voice"
    console.print(
        Panel(
            body,
            title=f"[bold white]{settings.assistant_name} AI — {title_mode}[/bold white]",
            border_style="cyan",
            expand=False,
        )
    )


def _render_voice_controls(hands_free: bool) -> None:
    if hands_free:
        console.print(
            "[dim]Hands-Free active — just speak! Press Ctrl+C anytime to stop listening and return to Push-to-Talk.[/dim]"
        )
    else:
        console.print(
            "[bold cyan]Controls:[/bold cyan] "
            "[bold][Space/Enter][/bold] Talk  "
            "[bold][h][/bold] Hands-Free  "
            "[bold][t][/bold] Type  "
            "[bold][r][/bold] Replay  "
            "[bold][s][/bold] Save  "
            "[bold][v][/bold] Voice ON/OFF  "
            "[bold][n][/bold] New  "
            "[bold][q][/bold] Quit"
        )


def _render_text_help() -> None:
    console.print(
        Panel(
            "[bold]/talk[/bold]        Record a single voice turn from your mic\n"
            "[bold]/voice[/bold]       Toggle Fish Audio voice synthesis & playback\n"
            "[bold]/replay[/bold]      Replay the last synthesized voice response\n"
            "[bold]/save [path][/bold] Save the last synthesized voice clip to disk\n"
            "[bold]/tts[/bold]         Toggle displaying Fish Audio tagged TTS payload\n"
            "[bold]/new[/bold]         Start a fresh conversation thread\n"
            "[bold]/history[/bold]     Show messages in the current thread\n"
            "[bold]/prompt[/bold]      Print the active system prompt sent to Ollama\n"
            "[bold]/help[/bold]        Show this help message\n"
            "[bold]/exit[/bold]        Quit Al-Zaeem AI",
            title="Commands",
            border_style="blue",
            expand=False,
        )
    )


def _render_and_speak(
    assistant_name: str,
    reply: BrainReply,
    *,
    show_tts: bool,
    auto_play: bool,
    show_transcript: bool = False,
) -> None:
    if reply.stt_error:
        console.print(f"[yellow]Mic / STT:[/yellow] {reply.stt_error}")
        return

    if show_transcript and reply.user_text:
        lang_tag = f" ({reply.detected_language})" if reply.detected_language else ""
        console.print(f"[bold yellow]You{lang_tag}:[/bold yellow] {reply.user_text}")

    console.print(f"[bold green]{assistant_name}:[/bold green] {reply.plain_text}")
    if show_tts:
        voice_suffix = f" | voice={reply.tts_reference_id}" if reply.tts_reference_id else ""
        tag_line = Text(
            f"  Fish Audio ({reply.tts_model}{voice_suffix}) -> ",
            style="dim magenta",
        )
        tag_line.append(reply.tts_text, style="dim")
        console.print(tag_line)

    if reply.tts_error:
        console.print(f"  [yellow]Voice warning:[/yellow] {reply.tts_error}")
        return

    if reply.audio_path:
        console.print(f"  [dim]Saved audio -> {reply.audio_path}[/dim]")

    if reply.audio_bytes and auto_play:
        dur_label = (
            f" ({reply.audio_duration:.1f}s)" if reply.audio_duration is not None else ""
        )
        try:
            with console.status(f"[magenta]Speaking{dur_label}...[/magenta]", spinner="dots"):
                play_audio(reply.audio_bytes, blocking=True)
        except KeyboardInterrupt:
            console.print("  [dim]Playback interrupted.[/dim]")
        except AudioPlaybackError as exc:
            console.print(f"  [yellow]Audio playback error:[/yellow] {exc}")


def _render_active_prompts(settings: Settings) -> None:
    """Display the active per-turn system prompt(s) sent to Ollama."""
    normalized = settings.default_language.strip().lower()
    if normalized in {"", "auto"}:
        languages = ("English", "Egyptian Arabic")
    else:
        languages = (settings.default_language.strip(),)

    for lang in languages:
        prompt = build_system_prompt(
            assistant_name=settings.assistant_name,
            language=lang,
            fish_tts_model=settings.fish_tts_model,
            fish_reference_id=settings.fish_reference_id,
        )
        console.print(
            Panel(
                prompt,
                title=f"Active System Prompt ({settings.ollama_model} · {lang})",
                border_style="magenta",
            )
        )


def _save_last_reply(
    last_reply: BrainReply | None,
    settings: Settings,
    custom_path: str = "",
) -> None:
    if not last_reply or not last_reply.audio_bytes:
        console.print("[dim]No synthesized audio available to save yet.[/dim]")
        return
    ext = last_reply.audio_format or settings.fish_audio_format
    if custom_path:
        out_path = Path(custom_path)
    else:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
        out_path = Path(".data/audio") / f"al_zaeem_{stamp}.{ext}"
    saved = save_audio(last_reply.audio_bytes, out_path)
    console.print(f"[green]Saved audio ->[/green] {saved}")


def _replay_last_reply(last_reply: BrainReply | None) -> None:
    if not last_reply or not last_reply.audio_bytes:
        console.print("[dim]No synthesized audio to replay yet.[/dim]")
        return
    try:
        with console.status("[magenta]Replaying...[/magenta]", spinner="dots"):
            play_audio(last_reply.audio_bytes, blocking=True)
    except KeyboardInterrupt:
        console.print("[dim]Replay interrupted.[/dim]")
    except AudioPlaybackError as exc:
        console.print(f"[yellow]Audio playback error:[/yellow] {exc}")


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="al-zaeem-ai",
        description=(
            "Al-Zaeem AI: Fast, free Voice-to-Voice & Text-to-Voice assistant powered by "
            "Ollama (qwen3.5:4b), faster-whisper, LangGraph, and Fish Audio s3-pro-free."
        ),
    )
    parser.add_argument(
        "message",
        nargs="?",
        help="Optional single-turn text message. Omit to launch interactive Text-to-Voice chat.",
    )
    parser.add_argument(
        "--audio-file",
        type=Path,
        default=None,
        help="Optional: run a single voice-to-voice turn using a recorded audio file.",
    )
    parser.add_argument(
        "--voice-chat",
        action="store_true",
        help="Optional: launch experimental Push-to-Talk microphone mode.",
    )
    parser.add_argument(
        "--hands-free",
        action="store_true",
        help="Optional: launch experimental hands-free microphone mode.",
    )
    parser.add_argument(
        "--thread",
        default=None,
        help="Conversation thread ID for SQLite memory persistence.",
    )
    parser.add_argument(
        "--no-memory",
        action="store_true",
        help="Use ephemeral in-memory state instead of SQLite persistence.",
    )
    parser.add_argument(
        "--no-voice",
        action="store_true",
        help="Disable Fish Audio TTS output synthesis (text replies only).",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="Synthesize Fish Audio speech without playing it on speakers.",
    )
    parser.add_argument(
        "--save-audio",
        type=Path,
        default=None,
        help="Save single-turn synthesized audio to this file path.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=None,
        help="Auto-save every synthesized turn into this directory.",
    )
    parser.add_argument(
        "--hide-tts",
        action="store_true",
        help="Hide the Fish Audio tagged payload line under replies.",
    )
    parser.add_argument(
        "--provider",
        choices=("ollama", "openrouter"),
        default=None,
        help="LLM brain provider: 'ollama' (local) or 'openrouter' (free cloud flow).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override LLM model ID for the chosen provider.",
    )
    parser.add_argument(
        "--show-prompt",
        action="store_true",
        help="Print the active Fish Audio system prompt and exit.",
    )
    return parser


def _run_streaming_text_turn(
    brain: AlZaeemBrain,
    assistant_name: str,
    user_text: str,
    *,
    thread_id: str,
    voice_on: bool,
    auto_play: bool,
    show_tts: bool,
) -> BrainReply:
    """Run a streaming Text-to-Voice turn (tokens print live, audio plays as it arrives)."""
    console.print(f"[bold green]{assistant_name}:[/bold green] ", end="")

    def _on_token(piece: str) -> None:
        sys.stdout.write(piece)
        sys.stdout.flush()

    try:
        reply = brain.chat_stream_voice(
            user_text,
            thread_id=thread_id,
            synthesize_voice=voice_on,
            play_to_speakers=voice_on and auto_play,
            on_token=_on_token,
        )
    except KeyboardInterrupt:
        console.print("\n  [dim]Interrupted.[/dim]")
        return BrainReply(
            tts_text="",
            plain_text="",
            raw_response="",
            tts_model=brain.settings.fish_tts_model,
            tts_reference_id=brain.settings.fish_reference_id,
            thread_id=thread_id,
            user_text=user_text,
        )
    except AudioPlaybackError as exc:
        console.print(f"\n  [yellow]Audio playback error:[/yellow] {exc}")
        return BrainReply(
            tts_text="",
            plain_text="",
            raw_response="",
            tts_model=brain.settings.fish_tts_model,
            tts_reference_id=brain.settings.fish_reference_id,
            thread_id=thread_id,
            user_text=user_text,
            tts_error=str(exc),
        )

    console.print()
    meta_parts: list[str] = []
    if reply.ttft_seconds is not None:
        meta_parts.append(f"text {reply.ttft_seconds:.2f}s")
    if reply.ttfa_seconds is not None:
        meta_parts.append(f"first audio {reply.ttfa_seconds:.2f}s")
    if reply.audio_duration is not None:
        meta_parts.append(f"clip {reply.audio_duration:.1f}s")
    if show_tts:
        if reply.tts_text:
            voice_suffix = f" | voice={reply.tts_reference_id}" if reply.tts_reference_id else ""
            tag_line = Text(
                f"  Fish Audio ({reply.tts_model}{voice_suffix}) -> ",
                style="dim magenta",
            )
            tag_line.append(reply.tts_text, style="dim")
            console.print(tag_line)
        if meta_parts:
            console.print(f"  [dim magenta]Timing | {' · '.join(meta_parts)}[/dim magenta]")
    if reply.tts_error:
        console.print(f"  [yellow]Voice warning:[/yellow] {reply.tts_error}")
    elif reply.audio_path:
        console.print(f"  [dim]Saved audio -> {reply.audio_path}[/dim]")
    return reply


def _run_text_loop(
    brain: AlZaeemBrain,
    settings: Settings,
    *,
    thread_id: str,
    voice_on: bool,
    fish_key_present: bool,
    show_tts: bool,
    auto_play: bool,
) -> None:
    _render_banner(
        settings,
        thread_id,
        mode_label="Text-to-Voice (/talk for mic turn)",
        stt_info="on-demand",
        voice_on=voice_on,
        fish_key_present=fish_key_present,
        llm_provider=brain.llm_provider,
        llm_model=brain.llm_model,
    )
    console.print("[dim]Commands: /talk  /voice  /replay  /save [path]  /tts  /new  /history  /prompt  /help  /exit[/dim]")
    last_reply: BrainReply | None = None

    while True:
        try:
            user_input = console.input("\n[bold yellow]You:[/bold yellow] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not user_input:
            continue

        lowered = user_input.lower()
        if lowered in {"/exit", "/quit", "exit", "quit"}:
            console.print("[dim]Goodbye![/dim]")
            break
        if lowered == "/help":
            _render_text_help()
            continue
        if lowered == "/tts":
            show_tts = not show_tts
            console.print(f"[dim]Fish Audio TTS payload is now {'visible' if show_tts else 'hidden'}.[/dim]")
            continue
        if lowered == "/voice":
            if not fish_key_present:
                console.print("[yellow]Cannot enable voice: FISH_API_KEY is not set in .env.[/yellow]")
                continue
            voice_on = not voice_on
            console.print(f"[cyan]Fish Audio voice is now {'ON' if voice_on else 'OFF'}.[/cyan]")
            continue
        if lowered == "/replay":
            _replay_last_reply(last_reply)
            continue
        if lowered == "/save" or lowered.startswith("/save "):
            _save_last_reply(last_reply, settings, user_input[5:].strip())
            continue
        if lowered == "/new":
            thread_id = f"thread-{uuid.uuid4().hex[:8]}"
            last_reply = None
            console.print(f"[cyan]Started new conversation thread:[/cyan] {thread_id}")
            continue
        if lowered == "/prompt":
            _render_active_prompts(settings)
            continue
        if lowered == "/history":
            history = brain.get_history(thread_id=thread_id)
            if not history:
                console.print("[dim]No messages in this thread yet.[/dim]")
            else:
                for msg in history:
                    role = "You" if msg.type == "human" else settings.assistant_name
                    console.print(f"[bold]{role}:[/bold] {msg.content}")
            continue
        if lowered == "/talk":
            try:
                with console.status(
                    "[bold red]Recording... press [Space] or [Enter] to stop (Esc to cancel)[/bold red]",
                    spinner="dots",
                ):
                    rec = record_push_to_talk(
                        sample_rate=settings.mic_sample_rate,
                        max_seconds=settings.mic_max_seconds,
                    )
            except AudioRecordingError as exc:
                console.print(f"[red]Mic error:[/red] {exc}")
                continue
            if rec.cancelled or rec.duration_seconds < 0.15:
                console.print("[dim]Recording cancelled or too short.[/dim]")
                continue
            with console.status("[cyan]Transcribing, thinking & synthesizing...[/cyan]", spinner="dots"):
                reply = brain.chat_voice(
                    rec.audio,
                    sample_rate=rec.sample_rate,
                    thread_id=thread_id,
                    synthesize_voice=voice_on,
                )
            if not reply.stt_error:
                last_reply = reply
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
                show_transcript=True,
            )
            continue

        if settings.stream_audio:
            reply = _run_streaming_text_turn(
                brain,
                settings.assistant_name,
                user_input,
                thread_id=thread_id,
                voice_on=voice_on,
                auto_play=auto_play,
                show_tts=show_tts,
            )
            last_reply = reply
        else:
            status_msg = (
                "[cyan]Thinking & synthesizing voice...[/cyan]"
                if voice_on
                else "[cyan]Thinking...[/cyan]"
            )
            with console.status(status_msg, spinner="dots"):
                reply = brain.chat(user_input, thread_id=thread_id, synthesize_voice=voice_on)

            last_reply = reply
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
            )


def _run_voice_loop(
    brain: AlZaeemBrain,
    settings: Settings,
    *,
    thread_id: str,
    voice_on: bool,
    fish_key_present: bool,
    show_tts: bool,
    auto_play: bool,
    hands_free: bool,
) -> None:
    with console.status(
        f"[cyan]Loading local faster-whisper ({settings.whisper_model})...[/cyan]",
        spinner="dots",
    ):
        warmed = brain.warmup_stt()
    stt_info = f"{warmed[0]}/{warmed[1]}" if warmed else settings.whisper_device

    _render_banner(
        settings,
        thread_id,
        mode_label="Hands-Free Voice-to-Voice" if hands_free else "Push-to-Talk Voice-to-Voice",
        stt_info=stt_info,
        voice_on=voice_on,
        fish_key_present=fish_key_present,
        llm_provider=brain.llm_provider,
        llm_model=brain.llm_model,
    )
    _render_voice_controls(hands_free)
    last_reply: BrainReply | None = None

    while True:
        if hands_free:
            try:
                with console.status(
                    "[bold red]Listening (hands-free)... speak now (Ctrl+C to pause)[/bold red]",
                    spinner="dots",
                ):
                    rec = record_until_silence(
                        sample_rate=settings.mic_sample_rate,
                        silence_threshold=settings.mic_silence_threshold,
                        silence_duration=settings.mic_silence_duration,
                        max_seconds=settings.mic_max_seconds,
                    )
            except AudioRecordingError as exc:
                console.print(f"[red]Mic error:[/red] {exc}")
                hands_free = False
                _render_voice_controls(hands_free)
                continue

            if rec.cancelled:
                hands_free = False
                console.print("\n[cyan]Switched back to Push-to-Talk mode.[/cyan]")
                _render_voice_controls(hands_free)
                continue
            if rec.duration_seconds < 0.2:
                continue

            with console.status("[cyan]Transcribing, thinking & synthesizing...[/cyan]", spinner="dots"):
                reply = brain.chat_voice(
                    rec.audio,
                    sample_rate=rec.sample_rate,
                    thread_id=thread_id,
                    synthesize_voice=voice_on,
                )
            if not reply.stt_error:
                last_reply = reply
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
                show_transcript=True,
            )
            continue

        console.print("\n[dim]Ready — press [Space] to talk, [t] to type, [h] hands-free, [q] quit:[/dim] ", end="")
        try:
            key = readchar.readkey()
        except KeyboardInterrupt:
            console.print("\n[dim]Goodbye![/dim]")
            break

        if key in {"q", "Q", "\x03"}:
            console.print("\n[dim]Goodbye![/dim]")
            break
        if key in {"h", "H"}:
            hands_free = True
            console.print("\n[cyan]Hands-Free mode enabled.[/cyan]")
            _render_voice_controls(hands_free)
            continue
        if key in {"r", "R"}:
            console.print()
            _replay_last_reply(last_reply)
            continue
        if key in {"s", "S"}:
            console.print()
            _save_last_reply(last_reply, settings)
            continue
        if key in {"v", "V"}:
            console.print()
            if not fish_key_present:
                console.print("[yellow]Cannot enable voice: FISH_API_KEY is not set in .env.[/yellow]")
            else:
                voice_on = not voice_on
                console.print(f"[cyan]Fish Audio voice output is now {'ON' if voice_on else 'OFF'}.[/cyan]")
            continue
        if key in {"n", "N"}:
            thread_id = f"thread-{uuid.uuid4().hex[:8]}"
            last_reply = None
            console.print(f"\n[cyan]Started new conversation thread:[/cyan] {thread_id}")
            continue
        if key in {"t", "T"}:
            console.print()
            try:
                typed = console.input("[bold yellow]You:[/bold yellow] ").strip()
            except (EOFError, KeyboardInterrupt):
                continue
            if not typed:
                continue
            with console.status(
                "[cyan]Thinking & synthesizing voice...[/cyan]" if voice_on else "[cyan]Thinking...[/cyan]",
                spinner="dots",
            ):
                reply = brain.chat(typed, thread_id=thread_id, synthesize_voice=voice_on)
            last_reply = reply
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
            )
            continue
        if key in {" ", "\r", "\n", readchar.key.SPACE, readchar.key.ENTER}:
            console.print()
            try:
                with console.status(
                    "[bold red]Recording... press [Space] or [Enter] to stop (Esc to cancel)[/bold red]",
                    spinner="dots",
                ):
                    rec = record_push_to_talk(
                        sample_rate=settings.mic_sample_rate,
                        max_seconds=settings.mic_max_seconds,
                    )
            except AudioRecordingError as exc:
                console.print(f"[red]Mic error:[/red] {exc}")
                continue
            if rec.cancelled or rec.duration_seconds < 0.15:
                console.print("[dim]Recording cancelled or too short.[/dim]")
                continue

            with console.status(
                f"[cyan]Captured {rec.duration_seconds:.1f}s — transcribing, thinking & synthesizing...[/cyan]",
                spinner="dots",
            ):
                reply = brain.chat_voice(
                    rec.audio,
                    sample_rate=rec.sample_rate,
                    thread_id=thread_id,
                    synthesize_voice=voice_on,
                )
            if not reply.stt_error:
                last_reply = reply
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
                show_transcript=True,
            )


def main(
    argv: list[str] | None = None,
    *,
    default_provider: LLMProvider | None = None,
) -> None:
    """Entry point for the `al-zaeem-ai` (Ollama) and `al-zaeem-openrouter` CLIs."""
    args = build_arg_parser().parse_args(argv)
    settings = get_settings()

    if args.show_prompt:
        _render_active_prompts(settings)
        return

    provider: LLMProvider = args.provider or default_provider or settings.llm_provider
    model_override: str | None = args.model

    if provider == "openrouter":
        or_health = check_openrouter_health(settings, model=model_override)
        if not or_health.api_key_configured or not or_health.key_valid:
            console.print(f"[bold red]OpenRouter check failed:[/bold red] {or_health.error}")
            sys.exit(1)
    else:
        health = check_ollama_health(settings)
        if not health.reachable or not health.model_installed:
            console.print(f"[bold red]Ollama check failed:[/bold red] {health.error}")
            sys.exit(1)

    thread_id = args.thread or settings.default_thread_id
    show_tts = not args.hide_tts
    fish_key_present = bool(
        settings.fish_api_key and settings.fish_api_key.get_secret_value().strip()
    )
    voice_on = (not args.no_voice) and settings.voice_enabled and fish_key_present
    auto_play = (not args.no_play) and settings.auto_play_audio

    with AlZaeemBrain(
        settings=settings,
        llm_provider=provider,
        llm_model=model_override,
        enable_voice=voice_on,
        persist_memory=not args.no_memory,
        save_audio_dir=args.save_dir,
    ) as brain:
        if args.audio_file is not None:
            if not args.audio_file.exists():
                console.print(f"[bold red]Audio file not found:[/bold red] {args.audio_file}")
                sys.exit(1)
            with console.status(
                "[cyan]Transcribing audio, thinking & synthesizing voice...[/cyan]",
                spinner="dots",
            ):
                reply = brain.chat_voice(
                    args.audio_file,
                    thread_id=thread_id,
                    synthesize_voice=voice_on,
                )
            if args.save_audio and reply.audio_bytes:
                saved = save_audio(reply.audio_bytes, args.save_audio)
                console.print(f"[dim]Saved audio -> {saved}[/dim]")
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
                show_transcript=True,
            )
            return

        if args.message:
            if settings.stream_audio:
                reply = _run_streaming_text_turn(
                    brain,
                    settings.assistant_name,
                    args.message,
                    thread_id=thread_id,
                    voice_on=voice_on,
                    auto_play=auto_play,
                    show_tts=show_tts,
                )
                if args.save_audio and reply.audio_bytes:
                    saved = save_audio(reply.audio_bytes, args.save_audio)
                    console.print(f"[dim]Saved audio -> {saved}[/dim]")
                return

            status_msg = (
                "[cyan]Thinking & synthesizing voice...[/cyan]"
                if voice_on
                else "[cyan]Thinking...[/cyan]"
            )
            with console.status(status_msg, spinner="dots"):
                reply = brain.chat(
                    args.message,
                    thread_id=thread_id,
                    synthesize_voice=voice_on,
                )
            if args.save_audio and reply.audio_bytes:
                saved = save_audio(reply.audio_bytes, args.save_audio)
                console.print(f"[dim]Saved audio -> {saved}[/dim]")
            _render_and_speak(
                settings.assistant_name,
                reply,
                show_tts=show_tts,
                auto_play=auto_play,
            )
            return

        if args.voice_chat or args.hands_free:
            _run_voice_loop(
                brain,
                settings,
                thread_id=thread_id,
                voice_on=voice_on,
                fish_key_present=fish_key_present,
                show_tts=show_tts,
                auto_play=auto_play,
                hands_free=args.hands_free,
            )
        else:
            _run_text_loop(
                brain,
                settings,
                thread_id=thread_id,
                voice_on=voice_on,
                fish_key_present=fish_key_present,
                show_tts=show_tts,
                auto_play=auto_play,
            )


def main_openrouter(argv: list[str] | None = None) -> None:
    """Dedicated CLI entry point running the OpenRouter free-model flow."""
    main(argv, default_provider="openrouter")


if __name__ == "__main__":
    main()
