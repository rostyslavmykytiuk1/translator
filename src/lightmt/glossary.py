"""Glossary terms at translation time (PLAN.md section 4.6). Standard library only.

File: UTF-8, one entry per line, `english term<TAB>other term`, and an optional third column
`exact` for entries that must appear letter for letter. Lines starting with # are comments.

Flexible entries found in a source sentence are appended to it after <term> marks: the model
was trained to use such terms, adapting their form where the language needs it. Exact
entries are replaced by a placeholder before translation and inserted after.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from lightmt.text import MAX_PLACEHOLDERS, PLACEHOLDERS, clean, get


@dataclass(frozen=True)
class Entry:
    en: str
    other: str
    exact: bool = False


@dataclass
class Match:
    target: str  # the term the output must contain
    exact: bool
    placeholder: str = ""  # exact entries: the placeholder standing in for the source term


def load_glossary(path: str | Path) -> list[Entry]:
    entries = []
    # utf-8-sig: files saved "UTF-8 with BOM" (Excel, Notepad) read the same as plain UTF-8
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        parts = [clean(p) for p in line.split("\t")]
        if len(parts) < 2 or not parts[0] or not parts[1]:
            raise ValueError(f"{path} line {n}: expected english term<TAB>other term")
        flag = parts[2].lower() if len(parts) > 2 else ""
        if flag not in ("", "exact"):
            raise ValueError(f"{path} line {n}: the third column may only be 'exact'")
        entries.append(Entry(parts[0], parts[1], flag == "exact"))
    return entries


def _pattern(term: str, rules: Any, exact: bool = False) -> re.Pattern:
    """Languages without spaces: the term anywhere, as written. Languages with spaces: whole
    words. A normal entry matches in any case, unless one of its words has a capital after
    its first letter ("US", "iPhone"): then only as written, so "US" does not match "us".
    An exact entry matches as written, except that a lowercase first letter may be a
    capital (at the start of a sentence), so exact "Go" does not match "go"."""
    body = re.escape(term).replace(r"\ ", r"\s+")
    if not get(rules, "spaces"):
        return re.compile(body)
    flags = re.IGNORECASE
    if exact or any(c.isupper() for w in term.split() for c in w[1:]):
        flags = 0
        if exact and term[0].islower():  # upper/title case may be longer: "ß" -> "SS"
            first = {term[0], term[0].upper(), term[0].title()}
            body = "(?:" + "|".join(re.escape(c) for c in sorted(first)) + ")" + \
                re.escape(term[1:]).replace(r"\ ", r"\s+")
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", flags)


def _keys(text: str, spaces: bool) -> set[str]:
    return set(re.findall(r"\w+", text.casefold())) if spaces else set(text)  # "SS" = "ß"


class Glossary:
    def __init__(self, entries: list[Entry]):
        self.entries = entries
        self._index: dict[tuple[str, bool], dict[str, list[tuple[Entry, re.Pattern]]]] = {}

    def _lookup(self, src: str, src_rules: Any):
        """Entries by the first word (or first character) of their source term, longest
        term first, so a sentence is matched only against entries that can occur in it."""
        spaces = bool(get(src_rules, "spaces"))
        if (src, spaces) not in self._index:
            index: dict[str, list[tuple[Entry, re.Pattern]]] = {}
            for e in sorted(self.entries, key=lambda e: len(e.en if src == "en" else e.other),
                            reverse=True):
                term = e.en if src == "en" else e.other
                pattern = _pattern(term, src_rules, e.exact)
                if not spaces:
                    keys = {term[0]}
                else:  # every case form of the first word (Turkish "ı" and "I" fold apart)
                    keys = {w[0].casefold() for w in (re.findall(r"\w+", v) for v in
                            (term, term.lower(), term.upper(), term.title())) if w} or {""}
                for key in keys:  # "" holds entries without letters or digits: always tried
                    index.setdefault(key, []).append((e, pattern))
            self._index[(src, spaces)] = index
        return self._index[(src, spaces)], spaces

    def apply(self, text: str, src: str, src_rules: Any, used: int = 0):
        """Find entries in a source sentence, longest first, without overlaps.
        Returns (text with exact terms replaced by placeholders, matches)."""
        index, spaces = self._lookup(src, src_rules)
        candidates, seen = [], set()  # an entry can sit under several keys: once each
        for key in _keys(text, spaces) | {""}:
            for c in index.get(key, []):
                if id(c[0]) not in seen:
                    seen.add(id(c[0]))
                    candidates.append(c)
        candidates.sort(key=lambda c: len(c[0].en if src == "en" else c[0].other), reverse=True)
        found: list[tuple[int, int, Entry]] = []
        taken = [False] * len(text)
        for e, pattern in candidates:
            for m in pattern.finditer(text):
                if not any(taken[m.start():m.end()]):
                    found.append((m.start(), m.end(), e))
                    for i in range(m.start(), m.end()):
                        taken[i] = True
        found.sort(key=lambda f: f[0])
        matches: list[Match] = []
        pieces, last = [], 0
        for start, end, e in found:
            target = e.other if src == "en" else e.en
            if e.exact and used < MAX_PLACEHOLDERS:
                ph = PLACEHOLDERS[used]
                used += 1
                pieces += [text[last:start], ph]
                last = end
                matches.append(Match(target, True, ph))
            elif all(m.target != target for m in matches if not m.exact):
                matches.append(Match(target, False))
        pieces.append(text[last:])
        return "".join(pieces), matches


def term_found(term: str, output: str, rules: Any) -> bool:
    """Is a flexible term in the output? Words that may change form count by prefix
    ("card" is found in "cards"); otherwise the whole term must appear."""
    if not get(rules, "spaces"):
        return term in output
    if not get(rules, "word_forms"):
        return bool(_pattern(term, rules).search(output))
    punctuation = ".,;:!?\"'()[]{}«»“”‘’"
    words = [w.strip(punctuation) for w in output.lower().split()]
    want = [w.strip(punctuation) for w in term.lower().split()]
    want = [w for w in want if w] or [term.lower()]
    for i in range(len(words) - len(want) + 1):
        if all(words[i + k].startswith(w) for k, w in enumerate(want)):
            return True
    return False
