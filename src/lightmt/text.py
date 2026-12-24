"""Text handling shared by data preparation and translation. Standard library only, so the
runtime archive needs nothing more. Language rules come from LanguageConfig-like objects
(any object with the same attributes, such as the dicts in an exported settings.json)."""

from __future__ import annotations

import re
import unicodedata
from typing import Any

PAD, UNK, BOS, EOS = "<pad>", "<unk>", "<s>", "</s>"
TERM = "<term>"
MAX_PLACEHOLDERS = 9
PLACEHOLDERS = [f"<ph{i}>" for i in range(1, MAX_PLACEHOLDERS + 1)]
CLAUSE_MARKS = ",;:，；：、"
CLOSERS = "\"'”’»)]}」』）】"

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"\s+")
_KEY_DROP = re.compile(r"[\W\d_]+")
# URLs and e-mail addresses are ASCII, so they end where other text starts, even without
# a space (Chinese text often runs straight on after a URL).
_URL = r"(?:https?://|www\.)[A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*[A-Za-z0-9/#=&_~%-]"
_EMAIL = r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
_SPECIAL = r"<(?:2[a-z]+|ph\d+|term)>"
# Strings that must survive translation unchanged: URLs, e-mail addresses, and text that
# looks like one of our special tokens (so a typed "<term>" cannot steer the model).
_PROTECT = re.compile(f"{_URL}|{_EMAIL}|{_SPECIAL}")
# Shared strings that training pairs may turn into placeholders: URLs, e-mail addresses and
# ASCII names or codes with a capital letter or a digit ("UNESCO", "COVID-19", "A4").
_SHAREABLE = re.compile(f"{_URL}|{_EMAIL}"
                        r"|(?<![A-Za-z0-9])(?=[A-Za-z0-9-]*[A-Z0-9])(?=[A-Za-z0-9-]*[A-Za-z])"
                        r"[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9](?![A-Za-z0-9])")
_NUMBER = re.compile(r"\d(?:[\d,.\u00a0\u202f]*\d)?")


def tag(lang: str) -> str:
    """The token that asks the model to write `lang`."""
    return f"<2{lang}>"


def get(rules: Any, name: str):
    """Read a language rule from a LanguageConfig or from a plain dict."""
    return rules[name] if isinstance(rules, dict) else getattr(rules, name)


def clean(text: str) -> str:
    """Unicode NFC, control characters removed, whitespace collapsed to single spaces."""
    text = unicodedata.normalize("NFC", text)
    return _SPACES.sub(" ", _CONTROL.sub(" ", text)).strip()


def dedup_key(text: str) -> str:
    """Key under which near-identical sentences count as duplicates: lowercase letters only."""
    return _KEY_DROP.sub("", text.lower()) or text


LETTER = re.compile(r"[^\W\d_]")


def script_ratio(text: str, script: re.Pattern) -> float:
    """Share of the letters in `text` that belong to the language's script (1.0 if none)."""
    letters = "".join(LETTER.findall(text))
    if not letters:
        return 1.0
    return len(script.findall(letters)) / len(letters)


def has_special(text: str) -> bool:
    return "<" in text and bool(re.search(_SPECIAL, text))


# ------------------------------------------------------------ sentences


def split_sentences(line: str, rules: Any) -> list[str]:
    """Split one line into sentences. In languages with spaces a mark ends a sentence only
    before whitespace and not after a known abbreviation or a single capital (an initial);
    full-width marks (as in Chinese) end a sentence directly."""
    marks = get(rules, "sentence_end")
    spaces = get(rules, "spaces")
    abbreviations = set(get(rules, "abbreviations"))
    sentences, start, i, n = [], 0, 0, len(line)
    while i < n:
        if line[i] not in marks:
            i += 1
            continue
        j = i
        while j < n and (line[j] in marks or line[j] in CLOSERS):
            j += 1
        full_width = unicodedata.east_asian_width(line[i]) in ("F", "W")
        at_space = j == n or line[j].isspace()
        if not (full_width or at_space or not spaces):
            i = j
            continue
        if line[i] == "." and at_space:
            words = line[start:i + 1].split()
            word = words[-1].lstrip("([{\"'“‘«") if words else ""  # "(e.g." is "e.g."
            if word in abbreviations or re.fullmatch(r"[A-Z]\.", word):
                i = j
                continue
        if not full_width and not at_space:  # a no-space language with an ASCII mark: "3.5"
            if line[i] == "." and j < n and line[j].isdigit():
                i = j
                continue
        sentences.append(line[start:j].strip())
        start = j
        i = j
    if line[start:].strip():
        sentences.append(line[start:].strip())
    return [s for s in sentences if s]


def join_sentences(parts: list[str], rules: Any) -> str:
    return (" " if get(rules, "spaces") else "").join(p for p in parts if p)


def split_clauses(sentence: str, too_long) -> list[str]:
    """Split a sentence that `too_long` rejects at the clause mark nearest its middle,
    repeatedly; a piece without clause marks is cut at the space nearest its middle, or
    in half."""
    if not too_long(sentence) or len(sentence) < 2:
        return [sentence]
    mid = len(sentence) // 2
    cuts = [i + 1 for i, c in enumerate(sentence[:-1]) if c in CLAUSE_MARKS]
    if not cuts:
        cuts = [i for i, c in enumerate(sentence) if c.isspace() and 0 < i < len(sentence) - 1]
    cut = min(cuts, key=lambda i: abs(i - mid)) if cuts else mid
    left, right = sentence[:cut].strip(), sentence[cut:].strip()
    if not left or not right:
        left, right = sentence[:mid], sentence[mid:]
    return split_clauses(left, too_long) + split_clauses(right, too_long)


# ---------------------------------------------------------- placeholders


def protect(text: str, used: int = 0) -> tuple[str, dict[str, str]]:
    """Replace URLs, e-mail addresses and special-token look-alikes by placeholders
    <ph1>, <ph2>, ... (numbering continues after `used`). Returns the new text and the
    placeholder -> original mapping. Strings beyond the last placeholder stay as they are,
    except special-token look-alikes, which are always defused."""
    mapping: dict[str, str] = {}

    def repl(m: re.Match) -> str:
        if len(mapping) + used >= MAX_PLACEHOLDERS:
            return m.group(0).replace("<", "‹").replace(">", "›") if m.group(0)[0] == "<" \
                else m.group(0)
        ph = PLACEHOLDERS[len(mapping) + used]
        mapping[ph] = m.group(0)
        return ph

    return _PROTECT.sub(repl, text), mapping


def restore(text: str, mapping: dict[str, str]) -> tuple[str, list[str]]:
    """Put the originals back; returns the text and the placeholders missing from it."""
    missing = []
    for ph, original in mapping.items():
        if ph in text:
            text = text.replace(ph, original)
        else:
            missing.append(ph)
    return text, missing


def shared_strings(a: str, b: str) -> list[str]:
    """Strings (names, codes, URLs) that appear unchanged in both sides of a pair."""
    found = []
    for m in _SHAREABLE.finditer(a):
        s = m.group(0)
        if s in found or len(s) < 2:
            continue
        if re.search(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])", b):
            found.append(s)
    return found


def numbers(text: str) -> list[str]:
    """Digit sequences in a sentence, separators removed, for the number check."""
    return sorted(re.sub(r"\D", "", m.group(0)) for m in _NUMBER.finditer(text))
