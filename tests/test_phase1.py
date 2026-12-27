"""Unit and integration tests for Al-Zaeem AI Phase 1."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from al_zaeem_ai.config import (
    DEFAULT_FISH_REFERENCE_ID,
    DEFAULT_FISH_TTS_MODEL,
    DEFAULT_OLLAMA_MODEL,
    Settings,
)
from al_zaeem_ai.graph import AlZaeemBrain
from al_zaeem_ai.prompts import build_system_prompt, detect_reply_language
from al_zaeem_ai.tts_sanitizer import (
    StreamingFishSanitizer,
    sanitize_for_fish_audio,
    strip_fish_tags,
)


class _FakeVoiceLLM(BaseChatModel):
    """Deterministic fake LangChain chat model for fast unit testing."""

    responses: list[str]
    seen_inputs: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "fake-voice-llm"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.seen_inputs.append(list(messages))
        idx = min(len(self.seen_inputs) - 1, len(self.responses) - 1)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.responses[idx]))])


def test_settings_defaults_and_validators(monkeypatch) -> None:
    monkeypatch.setenv("OLLAMA_MODEL", "")
    monkeypatch.setenv("FISH_TTS_MODEL", "")
    monkeypatch.setenv("FISH_REFERENCE_ID", "")
    monkeypatch.setenv("OLLAMA_REASONING", "false")

    settings = Settings(_env_file=None)
    assert settings.ollama_model == DEFAULT_OLLAMA_MODEL
    assert settings.fish_tts_model == DEFAULT_FISH_TTS_MODEL
    assert settings.fish_reference_id == DEFAULT_FISH_REFERENCE_ID
    assert settings.ollama_reasoning is False

    monkeypatch.setenv("OLLAMA_REASONING", "low")
    assert Settings(_env_file=None).ollama_reasoning == "low"


def test_system_prompt_targets_fish_s3_pro_free() -> None:
    ar_prompt = build_system_prompt(
        assistant_name="Al-Zaeem",
        language="Egyptian Arabic",
        fish_tts_model="s3-pro-free",
        fish_reference_id=DEFAULT_FISH_REFERENCE_ID,
    )
    assert "الزعيم" in ar_prompt
    assert "s3-pro-free" in ar_prompt
    assert DEFAULT_FISH_REFERENCE_ID in ar_prompt
    assert "العامية المصرية" in ar_prompt
    assert "1 to 2 crisp spoken sentences" in ar_prompt
    assert "[friendly]" in ar_prompt
    assert "[pause]" in ar_prompt
    assert "(happy)" in ar_prompt  # Explicitly forbids legacy S1 syntax
    assert "Markdown" in ar_prompt

    en_prompt = build_system_prompt(
        assistant_name="Al-Zaeem",
        language="English",
        fish_tts_model="s3-pro-free",
        fish_reference_id=DEFAULT_FISH_REFERENCE_ID,
    )
    assert "Al-Zaeem" in en_prompt
    assert "spoken English" in en_prompt
    assert "1 to 2 crisp spoken sentences" in en_prompt

    assert detect_reply_language("Hey, how are you?", "auto") == "English"
    assert detect_reply_language("إزيك يا زعيم؟", "auto") == "Egyptian Arabic"
    assert detect_reply_language("Hello", "Egyptian Arabic") == "Egyptian Arabic"


def test_sanitize_for_fish_audio_cleans_think_markdown_and_legacy_tags() -> None:
    raw = (
        "<think>Let me plan my reply carefully.</think>"
        "(happy) **Welcome back!** Here's what you need:\n"
        "- Check `ollama list` 😊\n"
        "- Visit [docs](https://example.com/docs) https://example.com\n"
        "[warm]"
    )
    cleaned = sanitize_for_fish_audio(raw)
    assert "<think>" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "😊" not in cleaned
    assert cleaned.startswith("[happy] ")
    assert not cleaned.endswith("[warm]")
    assert "Welcome back!" in cleaned
    assert "docs" in cleaned

    plain = strip_fish_tags(cleaned)
    assert "[" not in plain
    assert plain.startswith("Welcome back!")


def test_sanitize_adds_default_tag_when_missing() -> None:
    assert sanitize_for_fish_audio("Hello there!") == "[friendly] Hello there!"
    assert sanitize_for_fish_audio("Hello there!", default_tag=None) == "Hello there!"


def test_sanitize_handles_asterisk_stage_directions_before_italics() -> None:
    raw = "*chuckles* That is *really* cool *smiles* today."
    cleaned = sanitize_for_fish_audio(raw)
    assert cleaned == "[chuckle] That is really cool today."
    assert strip_fish_tags(cleaned) == "That is really cool today."


def test_streaming_sanitizer_handles_split_markdown_think_links_urls_and_tags() -> None:
    tokens = [
        "<thi",
        "nk>secret reasoning</th",
        "ink>",
        "(",
        "hap",
        "py) ",
        "*",
        "*Wel",
        "come",
        "*",
        "* back! 😊\n",
        "- ",
        "Check `ollama` ",
        "[docs](https://ex",
        "ample.com/docs) ",
        "https://example.com ",
        "*smiles* ",
        "[warm]",
    ]
    sanitizer = StreamingFishSanitizer(default_tag="friendly")
    tts_parts: list[str] = []
    display_parts: list[str] = []
    for tok in tokens:
        t_out, d_out = sanitizer.feed(tok)
        if t_out:
            tts_parts.append(t_out)
        if d_out:
            display_parts.append(d_out)
    t_tail, d_tail = sanitizer.flush()
    if t_tail:
        tts_parts.append(t_tail)
    if d_tail:
        display_parts.append(d_tail)

    full_tts = "".join(tts_parts)
    full_display = "".join(display_parts)
    assert full_tts == "[happy] Welcome back! Check ollama docs"
    assert full_display == "Welcome back! Check ollama docs"
    assert "<think>" not in full_tts
    assert "**" not in full_tts
    assert "https://" not in full_tts
    assert "😊" not in full_tts
    assert "[warm]" not in full_tts


def test_streaming_sanitizer_adds_default_tag_and_preserves_arabic() -> None:
    sanitizer = StreamingFishSanitizer(default_tag="friendly")
    tts1, disp1 = sanitizer.feed("أهلاً بيك ")
    tts2, disp2 = sanitizer.feed("يا زعيم!")
    tts3, disp3 = sanitizer.flush()
    assert tts1 + tts2 + tts3 == "[friendly] أهلاً بيك يا زعيم!"
    assert disp1 + disp2 + disp3 == "أهلاً بيك يا زعيم!"


def test_think_only_response_not_stored_in_history() -> None:
    settings = Settings(_env_file=None)
    fake_llm = _FakeVoiceLLM(
        responses=["<think>only internal reasoning</think>"],
        seen_inputs=[],
    )
    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        enable_voice=False,
        persist_memory=False,
    ) as brain:
        brain.chat("Hi", thread_id="think-only")
        history = brain.get_history(thread_id="think-only")

    assert len(history) == 2
    assert "<think>" not in str(history[1].content)


def test_langgraph_brain_memory_and_sqlite_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "memory.db"
    settings = Settings(
        _env_file=None,
        memory_db_path=db_file,
        max_history_messages=4,
    )
    fake_llm = _FakeVoiceLLM(
        responses=[
            "<think>greeting</think>[friendly] Hey there! Nice to meet you.",
            "[calm] You told me your name is Ahmed.",
        ],
        seen_inputs=[],
    )

    with AlZaeemBrain(settings=settings, llm=fake_llm, persist_memory=True) as brain:
        first = brain.chat("Hi, I'm Ahmed.", thread_id="session-1")
        assert first.tts_text == "[friendly] Hey there! Nice to meet you."
        assert first.plain_text == "Hey there! Nice to meet you."
        assert first.tts_model == "s3-pro-free"
        assert first.tts_reference_id == DEFAULT_FISH_REFERENCE_ID

        second = brain.chat("What is my name?", thread_id="session-1")
        assert second.tts_text == "[calm] You told me your name is Ahmed."

        # Verify system prompt + prior messages were sent to the LLM
        assert len(fake_llm.seen_inputs) == 2
        second_call_msgs = fake_llm.seen_inputs[1]
        assert second_call_msgs[0].type == "system"
        assert any("Ahmed" in str(m.content) for m in second_call_msgs[1:])
        # Stored assistant history must not leak <think> blocks
        assert all("<think>" not in str(m.content) for m in second_call_msgs)

    # Re-open SQLite checkpointer in a fresh brain instance and verify persistence
    with AlZaeemBrain(settings=settings, llm=fake_llm, persist_memory=True) as reopened:
        history = reopened.get_history(thread_id="session-1")
        assert len(history) == 4
        latest = reopened.get_latest_reply(thread_id="session-1")
        assert latest is not None
        assert latest.tts_text == "[calm] You told me your name is Ahmed."
        assert latest.tts_reference_id == DEFAULT_FISH_REFERENCE_ID


def test_dynamic_per_turn_english_and_arabic_system_prompt() -> None:
    settings = Settings(_env_file=None, default_language="auto")
    fake_llm = _FakeVoiceLLM(
        responses=[
            "[friendly] Hey! Ready when you are.",
            "[friendly] أهلاً بيك يا سيدي!",
        ],
        seen_inputs=[],
    )

    with AlZaeemBrain(
        settings=settings,
        llm=fake_llm,
        enable_voice=False,
        persist_memory=False,
    ) as brain:
        brain.chat("Hello there!", thread_id="bilingual")
        brain.chat("إزيك يا زعيم؟", thread_id="bilingual")

    assert "spoken English" in str(fake_llm.seen_inputs[0][0].content)
    assert "العامية المصرية" in str(fake_llm.seen_inputs[1][0].content)
