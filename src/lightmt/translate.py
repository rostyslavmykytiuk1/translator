"""Translate text with an exported model (PLAN.md section 4.5). Needs only CTranslate2 and
SentencePiece, no PyTorch, so it runs from the runtime archive.

    from lightmt.translate import Translator
    t = Translator("exported/enxx", glossary="glossary.tsv")
    t.translate("Hello, world.", to="xx")

    python -m lightmt.translate --model exported/enxx --to xx < input.txt > output.txt

Text is split into lines (kept exactly), sentences and, for very long sentences, clauses;
URLs, e-mail addresses and exact glossary terms travel as placeholders; numbers that differ
between input and output, missing glossary terms and outputs cut at the length limit are
reported as warnings.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from lightmt.glossary import Glossary, Match, load_glossary, term_found
from lightmt.text import (
    LETTER,
    MAX_PLACEHOLDERS,
    TERM,
    clean,
    join_sentences,
    mark_protected,
    numbers,
    placeholders,
    restore,
    split_clauses,
    split_sentences,
    tag,
    unmark,
)


@dataclass
class Translation:
    text: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Segment:
    pieces: list[str]
    mapping: dict[str, str]
    matches: list[Match]
    source: str
    to: str
    input_cut: bool = False


class Translator:
    def __init__(self, model_dir: str | Path, glossary: str | Path | None = None,
                 threads: int = 4, device: str = "cpu", beam_size: int = 4,
                 max_batch_size: int = 32):
        import ctranslate2
        import sentencepiece as spm

        d = Path(model_dir)
        self.settings = json.loads((d / "settings.json").read_text(encoding="utf-8"))
        self.lang = self.settings["lang"]
        self.languages = self.settings["languages"]
        self.sp = spm.SentencePieceProcessor(model_file=str(d / "sentencepiece.model"))
        self.model = ctranslate2.Translator(str(d), device=device, intra_threads=threads)
        self.beam_size, self.max_batch_size = beam_size, max_batch_size
        self.max_tokens = int(self.settings["max_sentence_tokens"])
        self.max_positions = int(self.settings.get("max_positions", 1024))
        # other-language tokens per English token, from the training data
        self.length_ratio = float(self.settings.get("length_ratio", 1.0)) or 1.0
        self.glossary = Glossary(load_glossary(glossary)) if glossary else None
        self._scripts = {c: re.compile(self.languages[c]["script"]) for c in self.languages}

    # -------------------------------------------------------------- public

    def translate(self, text: str, to: str, beam_size: int | None = None) -> str:
        return self.translate_with_report(text, to, beam_size).text

    def translate_with_report(self, text: str, to: str,
                              beam_size: int | None = None) -> Translation:
        return self.translate_many([text], to, beam_size)[0]

    def translate_many(self, texts: list[str], to: str, beam_size: int | None = None,
                       terms: list[list[str]] | None = None) -> list[Translation]:
        """Translate several texts at once (faster than one by one). `terms` optionally gives
        each text extra target-language terms the output should use (for one-sentence texts;
        they are added to every sentence of the text)."""
        src = self._source_lang(to)
        layout = []  # per text, per line: segment indices, or the line itself if blank
        segments: list[_Segment] = []
        for n, text in enumerate(texts):
            lines = []
            for raw in text.split("\n"):
                line = clean(raw)
                if not line:
                    lines.append(raw)  # blank or whitespace only: returned unchanged
                    continue
                # URLs and e-mail addresses become single marks before the line is split, so
                # their "?", "!" or ":" can never end a sentence or a clause; each segment
                # then numbers its own placeholders
                line, originals = mark_protected(line)
                idx = []
                def too_long(part: str, originals=originals) -> bool:  # counted as sent
                    return self._too_long(placeholders(part, originals)[0])

                for sentence in split_sentences(line, self.languages[src]):
                    for part in split_clauses(sentence, too_long):
                        idx.append(len(segments))
                        segments.append(self._segment(part, originals, src, to,
                                                      terms[n] if terms else []))
                lines.append(idx)
            layout.append(lines)
        outputs = self._run(segments, beam_size or self.beam_size)
        results = []
        for text, lines in zip(texts, layout, strict=True):
            warnings: list[str] = []
            out_lines = []
            for idx in lines:
                if isinstance(idx, str):
                    out_lines.append(idx)
                    continue
                parts = []
                for i in idx:
                    out, w = self._finish(segments[i], outputs[i], to)
                    parts.append(out)
                    warnings += w
                out_lines.append(join_sentences(parts, self.languages[to]))
            if self._looks_like(text, to):
                warnings.insert(0, f"the input already looks like '{to}' text")
            results.append(Translation("\n".join(out_lines), warnings))
        return results

    # ------------------------------------------------------------ internal

    def _source_lang(self, to: str) -> str:
        if to not in (self.lang, "en"):
            raise ValueError(f"this model translates between en and {self.lang}, not to '{to}'")
        return self.lang if to == "en" else "en"

    def _too_long(self, sentence: str) -> bool:
        return len(self.sp.encode(sentence)) > self.max_tokens

    def _looks_like(self, text: str, lang: str) -> bool:
        """Is most of the input in letters that only the target language uses?"""
        target, source = self._scripts[lang], self._scripts[self._source_lang(lang)]
        letters = LETTER.findall(text)
        if not letters:
            return False
        only_target = sum(1 for c in letters if target.match(c) and not source.match(c))
        return only_target > 0.5 * len(letters)

    def _segment(self, part: str, originals: list[str], src: str, to: str,
                 extra: list[str]) -> _Segment:
        """One sentence or clause, with marks for its line's protected strings (`originals`):
        they become placeholders here, and glossary terms are added."""
        text, mapping = placeholders(part, originals)
        source = unmark(part, originals)
        matches: list[Match] = [Match(t, False) for t in extra]
        if self.glossary is not None:
            text, found = self.glossary.apply(text, src, self.languages[src], len(mapping))
            matches += [m for m in found if m.exact or m.target not in extra]
            for m in matches:
                if m.exact:
                    mapping[m.placeholder] = m.target
        pieces = [tag(to)] + self.sp.encode(text, out_type=str)
        for m in matches:
            if not m.exact:
                pieces += [TERM] + self.sp.encode(m.target, out_type=str)
        assert len(mapping) <= MAX_PLACEHOLDERS
        cut = len(pieces) > self.max_positions - 1  # only with a very small position table
        return _Segment(pieces[: self.max_positions - 1], mapping, matches, source, to, cut)

    def _run(self, segments: list[_Segment], beam_size: int) -> list[tuple[list[str], bool]]:
        """Translate in batches of similar length; returns (pieces, hit the length limit)."""
        out: list[tuple[list[str], bool]] = [([], False)] * len(segments)
        order = sorted(range(len(segments)), key=lambda i: len(segments[i].pieces))
        for start in range(0, len(order), self.max_batch_size):
            idx = order[start:start + self.max_batch_size]
            longest = max(len(segments[i].pieces) for i in idx)
            ratio = self.length_ratio if segments[idx[0]].to != "en" else 1 / self.length_ratio
            limit = min(int(1.5 * max(1.0, ratio) * longest) + 10, self.max_positions - 1)
            res = self.model.translate_batch([segments[i].pieces for i in idx],
                                             beam_size=beam_size, max_decoding_length=limit,
                                             max_input_length=self.max_positions - 1)
            for i, r in zip(idx, res, strict=True):
                hyp = r.hypotheses[0]
                out[i] = (hyp, len(hyp) >= limit)
        return out

    def _finish(self, seg: _Segment, output: tuple[list[str], bool], to: str):
        pieces, cut = output
        text = self.sp.decode_pieces(pieces).strip()
        text, missing, unexpected = restore(text, seg.mapping)
        warnings = []
        if seg.input_cut:
            warnings.append(f"input too long for the model and cut: {seg.source!r}")
        if cut:
            warnings.append(f"output reached the length limit and may be cut: {seg.source!r}")
        for ph in missing:
            warnings.append(f"lost in translation: {seg.mapping[ph]!r} (in {seg.source!r})")
        if unexpected:
            warnings.append(f"the model wrote placeholders the input did not have (removed): "
                            f"{seg.source!r}")
        for m in seg.matches:
            if not m.exact and not term_found(m.target, text, self.languages[to]):
                warnings.append(f"glossary term not used: {m.target!r} (in {seg.source!r})")
        if numbers(seg.source) != numbers(text):
            warnings.append(f"numbers differ: {seg.source!r} -> {text!r}")
        return text, warnings


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m lightmt.translate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="exported model folder")
    p.add_argument("--to", required=True, help="target language: en or the other code")
    p.add_argument("--glossary", help="glossary TSV file")
    p.add_argument("--input", help="input file (default: standard input)")
    p.add_argument("--output", help="output file (default: standard output)")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--beam-size", type=int, default=4)
    p.add_argument("--quiet", action="store_true", help="do not print warnings")
    args = p.parse_args(argv)
    t = Translator(args.model, glossary=args.glossary, threads=args.threads,
                   beam_size=args.beam_size)
    # bytes, so a lone "\r" stays inside its line instead of becoming a line break
    text = Path(args.input).read_bytes().decode("utf-8") if args.input else sys.stdin.read()
    text = text.removeprefix("\ufeff").replace("\r\n", "\n")  # BOM; Windows line ends
    lines = text.split("\n")
    trailing = lines and lines[-1] == ""
    if trailing:
        lines = lines[:-1]
    results = []
    for start in range(0, len(lines), 1000):  # a large file in parts, each one batch
        results += t.translate_many(lines[start:start + 1000], args.to)
    out = "\n".join(r.text for r in results) + ("\n" if trailing else "")
    if args.output:
        Path(args.output).write_text(out, encoding="utf-8")
    else:
        sys.stdout.write(out)
    if not args.quiet:
        for n, r in enumerate(results, 1):
            for w in r.warnings:
                print(f"line {n}: {w}", file=sys.stderr)


if __name__ == "__main__":
    main()
