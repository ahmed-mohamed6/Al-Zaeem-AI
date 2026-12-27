"""Concise, bilingual system prompts for Ollama (`qwen3.5:4b`) -> Fish Audio `s3-pro-free`.

Design goals:
- Ultra-short spoken replies (1–2 crisp sentences, ~10–25 words) for low LLM + TTS
  latency and natural voice conversation.
- Clean support for BOTH English and Egyptian Arabic (العامية المصرية) without
  cross-language mixing on compact local models, via `detect_reply_language()`.
- Fish Audio `s3-pro-free` inline square-bracket tags (`[friendly]`, `[warm]`,
  `[confident]`, `[chuckle]`, `[pause]`) with zero Markdown, lists, or emojis.
"""

from __future__ import annotations

import re

# Canonical Fish Audio S3 Pro inline tags recommended for Al-Zaeem voice responses.
FISH_EMOTION_TAGS: tuple[str, ...] = (
    "friendly",
    "calm",
    "warm",
    "happy",
    "excited",
    "empathetic",
    "curious",
    "confident",
    "serious",
    "sad",
    "surprised",
    "nervous",
    "whispering",
)

FISH_PACING_AND_SOUND_TAGS: tuple[str, ...] = (
    "pause",
    "break",
    "long pause",
    "chuckle",
    "laughing",
    "sigh",
)

ALL_KNOWN_FISH_TAGS: frozenset[str] = frozenset(
    FISH_EMOTION_TAGS + FISH_PACING_AND_SOUND_TAGS
)

_ARABIC_SCRIPT_RE = re.compile(r"[\u0600-\u06FF]")


def detect_reply_language(user_text: str, configured_language: str = "auto") -> str:
    """Resolve the target spoken language for the current turn.

    When `configured_language` is `"auto"`, Arabic script selects `"Egyptian Arabic"`
    and Latin/other text selects `"English"`. Keeping each turn's prompt locked to
    one language prevents compact local models from mixing languages.
    """
    normalized = configured_language.strip().lower()
    if normalized not in {"", "auto"}:
        return configured_language.strip()
    if _ARABIC_SCRIPT_RE.search(user_text or ""):
        return "Egyptian Arabic"
    return "English"


def build_system_prompt(
    assistant_name: str = "Al-Zaeem",
    language: str = "auto",
    fish_tts_model: str = "s3-pro-free",
    fish_reference_id: str | None = "58eea55e4c9d4a539e0e9e59fdff298a",
) -> str:
    """Build a short, high-adherence system prompt for Ollama -> Fish Audio `s3-pro-free`."""
    normalized_lang = language.strip().lower()
    is_egyptian_arabic = normalized_lang in {
        "egyptian arabic",
        "ar",
        "ar-eg",
        "arabic",
        "egyptian",
        "مصري",
        "عامية مصرية",
    }

    if is_egyptian_arabic:
        display_name = "الزعيم" if assistant_name.lower() in {"al-zaeem", "alzaem"} else assistant_name
        persona = (
            f"You are {display_name}, a sharp, witty, charismatic personal voice assistant "
            f"speaking via Fish Audio {fish_tts_model} (voice ID: {fish_reference_id or 'default'})."
        )
        language_rule = (
            "Reply ONLY in short, natural Egyptian Arabic (العامية المصرية). "
            "Never use English words unless unavoidable, and always keep bracket tags in English."
        )
        examples = f"""EXAMPLES:
User: إزيك يا زعيم؟
Assistant: [friendly] أهلاً بيك يا سيدي، أنا تمام! قولّي محتاج إيه النهاردة؟

User: اديني نصيحة عشان أركز في الشغل.
Assistant: [confident] اقفل إشعارات الموبايل عشرين دقيقة، وامسك مهمة واحدة بس لحد ما تخلصها.

User: كان يومي متعب أوي النهاردة.
Assistant: [empathetic] حقك ترتاح والله! [warm] خد نفس عميق وافصل شوية عن الدنيا."""
    else:
        persona = (
            f"You are {assistant_name}, a sharp, warm, witty personal voice assistant "
            f"speaking via Fish Audio {fish_tts_model} (voice ID: {fish_reference_id or 'default'})."
        )
        if normalized_lang in {"", "auto", "english", "en"}:
            language_rule = (
                "Reply ONLY in clear, natural spoken English. "
                "Keep bracket tags in English."
            )
        else:
            language_rule = (
                f"Reply ONLY in clear, natural spoken {language}. "
                "Keep bracket tags in English."
            )
        examples = f"""EXAMPLES:
User: Hey, who are you?
Assistant: [friendly] Hey! I'm {assistant_name}, your personal voice assistant. What do you need?

User: Give me a quick tip to focus better.
Assistant: [confident] Silence your phone for twenty minutes and finish just one small task before switching.

User: I had a rough day at work.
Assistant: [empathetic] Sorry to hear that. [warm] Take a breather and tell me what happened if you want."""

    return f"""{persona}
Your text is spoken aloud directly by Fish Audio. Write strictly for spoken audio.

LENGTH & STYLE (STRICT):
1. Keep replies VERY SHORT: 1 to 2 crisp spoken sentences (around 10 to 25 words max), unless the user explicitly asks for a detailed explanation.
2. Answer directly right away. Never add filler openers ("Sure, I'd be happy to...") or closing fluff ("Let me know if you need anything else!").
3. Plain spoken prose ONLY: NO Markdown (**bold**, *italics*, # headings, backticks), NO bullet or numbered lists, NO URLs, NO emojis.
4. {language_rule}
5. If you don't know a live fact (weather, news, today's prices), say so in one short sentence.

FISH AUDIO TAGS:
1. Start every reply with ONE square-bracket emotion tag: [friendly], [warm], [confident], [calm], [excited], [empathetic], [curious], [surprised], [serious], or [whispering].
2. Optionally add at most ONE extra cue like [pause] or [chuckle] before a phrase when natural.
3. Never use legacy (happy) parentheses, XML tags, *asterisks*, or a trailing tag at the end with no words after it.

{examples}"""
