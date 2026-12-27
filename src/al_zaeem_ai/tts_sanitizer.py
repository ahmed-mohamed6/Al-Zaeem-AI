"""Post-processing helpers to ensure LLM output is clean for Fish Audio `s3-pro-free`."""

from __future__ import annotations

import re

from al_zaeem_ai.prompts import ALL_KNOWN_FISH_TAGS

# Matches reasoning blocks like <think>...</think> (including unclosed trailing blocks).
_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", flags=re.DOTALL | re.IGNORECASE)

# Matches fenced code blocks ```...```
_FENCED_CODE_RE = re.compile(r"```[\s\S]*?```")

# Matches markdown links [label](url) -> keep label
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")

# Matches bare URLs
_URL_RE = re.compile(r"https?://\S+")

# Matches markdown headings at line start
_HEADING_RE = re.compile(r"^\s{0,3}#{1,6}\s+", flags=re.MULTILINE)

# Matches bullet or numbered list prefixes at line start
_LIST_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[.)])\s+", flags=re.MULTILINE)

# Matches bold/italic/strikethrough/inline code wrappers
_BOLD_ITALIC_RE = re.compile(r"(\*\*\*|\*\*|__|\*|~~|`)(.+?)\1")

# Matches standalone asterisk stage directions like *smiles* or *chuckles*
_ASTERISK_ACTION_RE = re.compile(r"\*([a-zA-Z][a-zA-Z\s]{1,24})\*")

# Known stage-direction cues inside *...* that map to Fish Audio tags
_STAGE_DIRECTION_TO_FISH_TAG: dict[str, str] = {
    "chuckle": "chuckle",
    "chuckles": "chuckle",
    "chuckles softly": "chuckle",
    "laugh": "laughing",
    "laughs": "laughing",
    "laughing": "laughing",
    "laughs softly": "laughing",
    "sigh": "sigh",
    "sighs": "sigh",
    "sighs softly": "sigh",
    "whisper": "whispering",
    "whispers": "whispering",
    "whispering": "whispering",
    "pause": "pause",
    "pauses": "pause",
}

# Non-verbal stage directions inside *...* that should be stripped rather than spoken
_REMOVABLE_STAGE_DIRECTIONS: frozenset[str] = frozenset(
    {
        "smile",
        "smiles",
        "smiling",
        "smiles warmly",
        "grin",
        "grins",
        "grinning",
        "nod",
        "nods",
        "nodding",
        "wink",
        "winks",
        "winking",
        "shrug",
        "shrugs",
        "shrugging",
        "clears throat",
        "takes a deep breath",
        "deep breath",
        "breathes deeply",
    }
)

# Matches Fish Audio square bracket tags like [friendly], [long pause], [warm, gentle]
_FISH_TAG_RE = re.compile(r"\[[^\]]{1,48}\]")

# Matches legacy S1 parenthetical emotion/sound tags like (happy), (laughing), (pause)
_LEGACY_PAREN_TAG_RE = re.compile(
    r"(^|[\s.!?])\(\s*([a-zA-Z][a-zA-Z\s-]{1,24})\s*\)",
    flags=re.MULTILINE,
)

# Common emoji Unicode ranges
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0001F1E0-\U0001F1FF"
    "\uFE0F"
    "]+",
    flags=re.UNICODE,
)


def _upgrade_legacy_paren_tag(match: re.Match[str]) -> str:
    prefix = match.group(1)
    candidate = match.group(2).strip().lower()
    if candidate in ALL_KNOWN_FISH_TAGS:
        return f"{prefix}[{candidate}]"
    return match.group(0)


def _classify_asterisk_action(inner: str) -> tuple[str, str]:
    """Classify text inside `*...*` as a Fish tag, removable stage direction, or italic text."""
    normalized = " ".join(inner.strip().lower().split())
    if normalized in _STAGE_DIRECTION_TO_FISH_TAG:
        return ("tag", f"[{_STAGE_DIRECTION_TO_FISH_TAG[normalized]}]")
    if normalized in _REMOVABLE_STAGE_DIRECTIONS:
        return ("remove", "")
    return ("italic", inner)


def _handle_asterisk_action(match: re.Match[str]) -> str:
    kind, replacement = _classify_asterisk_action(match.group(1))
    if kind == "tag":
        return f" {replacement} "
    if kind == "remove":
        return " "
    return match.group(0)


def sanitize_for_fish_audio(text: str, default_tag: str | None = "friendly") -> str:
    """Clean model output into Fish Audio `s3-pro-free` ready spoken text.

    - Strips `<think>...</think>` blocks if reasoning leaked into content.
    - Converts legacy S1 `(tag)` markers for known Fish tags into `[tag]`.
    - Handles `*chuckles*`/`*smiles*` stage directions before unwrapping emphasis.
    - Removes Markdown syntax, raw URLs, code fences, bullet prefixes, and emojis.
    - Collapses extra newlines/whitespace into natural spoken text.
    - Optionally prepends `[default_tag]` if the model forgot a leading emotion tag.
    """
    if not text:
        return ""

    cleaned = _THINK_BLOCK_RE.sub("", text)
    cleaned = _FENCED_CODE_RE.sub(" ", cleaned)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _HEADING_RE.sub("", cleaned)
    cleaned = _LIST_PREFIX_RE.sub("", cleaned)

    # Convert known legacy (emotion) tags and *stage directions* before emphasis unwrapping
    cleaned = _LEGACY_PAREN_TAG_RE.sub(_upgrade_legacy_paren_tag, cleaned)
    cleaned = _ASTERISK_ACTION_RE.sub(_handle_asterisk_action, cleaned)

    # Unwrap markdown emphasis (`**bold**`, `*italic*`, `` `code` ``)
    prev = None
    while prev != cleaned:
        prev = cleaned
        cleaned = _BOLD_ITALIC_RE.sub(r"\2", cleaned)

    # Remove stray markdown markers
    cleaned = cleaned.replace("`", "").replace("**", "")

    # Strip emojis
    cleaned = _EMOJI_RE.sub("", cleaned)

    # Normalize lines & spaces into smooth spoken text
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    cleaned = " ".join(lines)
    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"(\[[^\]]+\])(?=\S)", r"\1 ", cleaned)
    # Remove any dangling tags at the very end with no following spoken text
    cleaned = re.sub(r"(?:\s*\[[^\]]{1,48}\])+\s*$", "", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()

    if not cleaned:
        return ""

    if default_tag and not cleaned.startswith("["):
        cleaned = f"[{default_tag}] {cleaned}"

    return cleaned


def strip_fish_tags(text: str) -> str:
    """Return human-readable text with Fish Audio `[tag]` markers removed."""
    if not text:
        return ""
    plain = _FISH_TAG_RE.sub("", text)
    plain = re.sub(r"\s+([,.!?;:])", r"\1", plain)
    plain = re.sub(r"\s{2,}", " ", plain).strip()
    return plain


_LINE_HEADING_PREFIX_RE = re.compile(r"^[ \t]{0,3}#{1,6}[ \t]+")
_LINE_LIST_PREFIX_RE = re.compile(r"^[ \t]*(?:[-*•]+|\d+[.)])[ \t]+")
_PARTIAL_LINE_PREFIX_RE = re.compile(r"^[ \t]*(?:#{1,6}|[-*•]+|\d+[.)]?)$")
_PARTIAL_PAREN_TAG_RE = re.compile(r"^\(\s*[a-zA-Z\s-]*$")
_FULL_PAREN_TAG_RE = re.compile(r"^\(\s*([a-zA-Z][a-zA-Z\s-]{1,24})\s*\)")
_PARTIAL_ASTERISK_ACTION_RE = re.compile(r"^\*[a-zA-Z\s]+$")
_STREAM_SPECIAL_CHARS = frozenset("\r\n \t<`*_[~(")
_NO_SPACE_BEFORE_PUNCT = frozenset(",.!?;:")
_BOUNDARY_PREV_CHARS = frozenset({"", " ", "\t", "\n", ".", "!", "?", "]", "(", "["})


class StreamingFishSanitizer:
    """Incremental sanitizer turning streamed LLM tokens into `(tts_chunk, display_chunk)`.

    - `tts_chunk` preserves Fish Audio `[tag]` markers (upgrading legacy `(happy)` tags,
      handling `*chuckles*`/`*smiles*`, prepending `[default_tag]` when omitted, and
      dropping dangling trailing tags at end-of-stream).
    - `display_chunk` contains clean human-readable spoken text without Fish `[tag]` cues.
    - Strips `<think>...</think>`, fenced code blocks, Markdown formatting, URLs, and
      emojis even when syntax spans arbitrary token boundaries.
    """

    def __init__(self, default_tag: str | None = "friendly") -> None:
        self.default_tag = default_tag
        self._buf = ""
        self._in_think = False
        self._in_code_fence = False
        self._in_url = False
        self._at_line_start = True
        self._pending_tags: list[str] = []
        self._pending_space = False
        self._emitted_any_tts = False
        self._emitted_any_display = False
        self._prev_char = ""

    def feed(self, token: str) -> tuple[str, str]:
        """Feed the next raw LLM token and return `(tts_chunk, display_chunk)` ready now."""
        if not token:
            return ("", "")
        self._buf += token
        return self._drain(final=False)

    def flush(self) -> tuple[str, str]:
        """Flush buffered text at end-of-stream and drop any dangling trailing tags."""
        result = self._drain(final=True)
        self._pending_tags.clear()
        self._pending_space = False
        return result

    def _drain(self, *, final: bool) -> tuple[str, str]:
        tts_out: list[str] = []
        display_out: list[str] = []

        def emit_text(segment: str) -> None:
            cleaned = _EMOJI_RE.sub("", segment)
            if not cleaned:
                return
            starts_with_punct = cleaned[0] in _NO_SPACE_BEFORE_PUNCT
            had_tags = bool(self._pending_tags)
            need_space = self._pending_space and not starts_with_punct

            if not self._emitted_any_tts:
                if self._pending_tags:
                    prefix = " ".join(self._pending_tags) + " "
                elif self.default_tag:
                    prefix = f"[{self.default_tag}] "
                else:
                    prefix = ""
                self._pending_tags.clear()
                self._pending_space = False
                tts_out.append(prefix + cleaned)
                self._emitted_any_tts = True
            else:
                if self._pending_tags:
                    tag_block = " ".join(self._pending_tags)
                    tts_out.append(f" {tag_block} {cleaned}")
                    self._pending_tags.clear()
                else:
                    spacer = " " if need_space else ""
                    tts_out.append(spacer + cleaned)
                self._pending_space = False

            if not self._emitted_any_display:
                display_out.append(cleaned)
                self._emitted_any_display = True
            else:
                display_spacer = (
                    " " if (need_space or (had_tags and not starts_with_punct)) else ""
                )
                display_out.append(display_spacer + cleaned)

        while self._buf:
            # 1. Inside <think>...</think>
            if self._in_think:
                end_idx = self._buf.lower().find("</think>")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + len("</think>") :]
                    self._in_think = False
                    continue
                if final:
                    self._buf = ""
                    break
                if len(self._buf) > 7:
                    self._buf = self._buf[-7:]
                break

            # 2. Inside fenced code block ```...```
            if self._in_code_fence:
                end_idx = self._buf.find("```")
                if end_idx != -1:
                    self._buf = self._buf[end_idx + 3 :]
                    self._in_code_fence = False
                    if self._emitted_any_tts:
                        self._pending_space = True
                    self._prev_char = " "
                    continue
                if final:
                    self._buf = ""
                    break
                if len(self._buf) > 2:
                    self._buf = self._buf[-2:]
                break

            # 3. Inside a bare URL http(s)://...
            if self._in_url:
                ws_match = re.search(r"\s", self._buf)
                if ws_match is not None:
                    self._buf = self._buf[ws_match.start() :]
                    self._in_url = False
                    continue
                self._buf = ""
                break

            # 4. Line-start Markdown heading / list prefixes
            if self._at_line_start:
                if self._buf[0] in "\r\n":
                    self._buf = self._buf[1:]
                    if self._emitted_any_tts:
                        self._pending_space = True
                    self._prev_char = "\n"
                    continue

                heading_m = _LINE_HEADING_PREFIX_RE.match(self._buf)
                if heading_m:
                    self._buf = self._buf[heading_m.end() :]
                    self._at_line_start = False
                    self._prev_char = " "
                    continue

                list_m = _LINE_LIST_PREFIX_RE.match(self._buf)
                if list_m:
                    self._buf = self._buf[list_m.end() :]
                    self._at_line_start = False
                    self._prev_char = " "
                    continue

                if not final and len(self._buf) <= 10:
                    if _PARTIAL_LINE_PREFIX_RE.match(self._buf) or (
                        self._buf.strip(" \t") == "" and len(self._buf) <= 6
                    ):
                        break

                stripped = self._buf.lstrip(" \t")
                if len(stripped) != len(self._buf):
                    self._buf = stripped
                    if self._emitted_any_tts:
                        self._pending_space = True
                    self._prev_char = " "
                self._at_line_start = False
                if not self._buf:
                    break

            ch = self._buf[0]

            # 5. Newlines
            if ch in "\r\n":
                self._buf = self._buf[1:]
                self._at_line_start = True
                if self._emitted_any_tts:
                    self._pending_space = True
                self._prev_char = "\n"
                continue

            # 6. Horizontal whitespace
            if ch in " \t":
                i = 1
                while i < len(self._buf) and self._buf[i] in " \t":
                    i += 1
                self._buf = self._buf[i:]
                if self._emitted_any_tts:
                    self._pending_space = True
                self._prev_char = " "
                continue

            # 7. Potential <think> opening tag
            if ch == "<":
                lowered = self._buf[:7].lower()
                if lowered == "<think>":
                    self._buf = self._buf[7:]
                    self._in_think = True
                    continue
                if not final and "<think>".startswith(lowered):
                    break
                emit_text("<")
                self._buf = self._buf[1:]
                self._prev_char = "<"
                continue

            # 8. Code fence ``` or inline code `
            if ch == "`":
                if self._buf.startswith("```"):
                    self._buf = self._buf[3:]
                    self._in_code_fence = True
                    if self._emitted_any_tts:
                        self._pending_space = True
                    continue
                if not final and len(self._buf) <= 2 and set(self._buf) == {"`"}:
                    break
                self._buf = self._buf[1:]
                continue

            # 9. Bold / italic / asterisk stage directions
            if ch == "*":
                if self._buf.startswith("***"):
                    self._buf = self._buf[3:]
                    continue
                if self._buf.startswith("**"):
                    if not final and self._buf == "**":
                        break
                    self._buf = self._buf[2:]
                    continue
                if not final and self._buf == "*":
                    break

                # Preserve isolated math multiplication like "2 * 3"
                if (
                    self._prev_char == " "
                    and len(self._buf) > 1
                    and self._buf[1] == " "
                ):
                    emit_text("*")
                    self._prev_char = "*"
                    self._buf = self._buf[1:]
                    continue

                close_idx = self._buf.find("*", 1, 27)
                if close_idx != -1:
                    inner = self._buf[1:close_idx]
                    kind, replacement = _classify_asterisk_action(inner)
                    if kind == "tag":
                        self._buf = self._buf[close_idx + 1 :]
                        self._pending_tags.append(replacement)
                        self._prev_char = "]"
                        continue
                    if kind == "remove":
                        self._buf = self._buf[close_idx + 1 :]
                        if self._emitted_any_tts:
                            self._pending_space = True
                        self._prev_char = " "
                        continue
                    # Italic emphasis (*word*): strip opening delimiter and continue
                    self._buf = self._buf[1:]
                    continue

                if (
                    not final
                    and len(self._buf) < 27
                    and _PARTIAL_ASTERISK_ACTION_RE.match(self._buf)
                ):
                    break

                self._buf = self._buf[1:]
                continue

            # 10. Double underscore __ or strikethrough ~~
            if ch in "_~":
                if self._buf.startswith(ch * 2):
                    self._buf = self._buf[2:]
                    continue
                if not final and len(self._buf) == 1:
                    break
                emit_text(ch)
                self._buf = self._buf[1:]
                self._prev_char = ch
                continue

            # 11. Fish Audio [tag] or Markdown link [label](https://...)
            if ch == "[":
                close_idx = self._buf.find("]", 1, 65)
                if close_idx == -1:
                    if not final and len(self._buf) < 65 and "\n" not in self._buf:
                        break
                    emit_text("[")
                    self._buf = self._buf[1:]
                    self._prev_char = "["
                    continue

                if close_idx + 1 == len(self._buf) and not final:
                    break

                if close_idx + 1 < len(self._buf) and self._buf[close_idx + 1] == "(":
                    paren_end = self._buf.find(")", close_idx + 2, 260)
                    if (
                        paren_end == -1
                        and not final
                        and len(self._buf) < 260
                        and "\n" not in self._buf[close_idx:]
                    ):
                        break
                    if paren_end != -1:
                        candidate = self._buf[: paren_end + 1]
                        if _MD_LINK_RE.fullmatch(candidate):
                            label = self._buf[1:close_idx]
                            self._buf = self._buf[paren_end + 1 :]
                            if label:
                                emit_text(label)
                                self._prev_char = label[-1]
                            continue

                if 1 <= close_idx - 1 <= 48:
                    tag = self._buf[: close_idx + 1]
                    self._buf = self._buf[close_idx + 1 :]
                    self._pending_tags.append(tag)
                    self._prev_char = "]"
                    continue

                emit_text("[")
                self._buf = self._buf[1:]
                self._prev_char = "["
                continue

            # 12. Legacy parenthetical emotion tag (happy)
            if ch == "(":
                if self._prev_char in _BOUNDARY_PREV_CHARS:
                    paren_m = _FULL_PAREN_TAG_RE.match(self._buf)
                    if paren_m:
                        candidate = paren_m.group(1).strip().lower()
                        if candidate in ALL_KNOWN_FISH_TAGS:
                            self._buf = self._buf[paren_m.end() :]
                            self._pending_tags.append(f"[{candidate}]")
                            self._prev_char = "]"
                            continue
                    elif (
                        not final
                        and len(self._buf) < 30
                        and _PARTIAL_PAREN_TAG_RE.match(self._buf)
                    ):
                        break
                emit_text("(")
                self._buf = self._buf[1:]
                self._prev_char = "("
                continue

            # 13. Bare URL http:// or https:// at word boundary
            if ch in "hH" and self._prev_char in _BOUNDARY_PREV_CHARS:
                lower_prefix = self._buf[:8].lower()
                if lower_prefix.startswith("http://") or lower_prefix.startswith("https://"):
                    ws_match = re.search(r"\s", self._buf)
                    if ws_match is not None:
                        self._buf = self._buf[ws_match.start() :]
                        continue
                    self._buf = ""
                    if not final:
                        self._in_url = True
                    break
                if not final and (
                    "http://".startswith(lower_prefix)
                    or "https://".startswith(lower_prefix)
                ):
                    break

            # 14. Normal text run
            end = 1
            while end < len(self._buf) and self._buf[end] not in _STREAM_SPECIAL_CHARS:
                end += 1
            run = self._buf[:end]
            self._buf = self._buf[end:]
            emit_text(run)
            self._prev_char = run[-1]

        return ("".join(tts_out), "".join(display_out))
