"""Score an exported model on a test set (PLAN.md section 4.7).

    python -m lightmt.evaluate --model exported/enxx --english test.en --other test.xx \\
        --out evals/enxx [--glossary-test 500] [--speed 200]

Writes scores.json (chrF and BLEU per direction with the sacreBLEU signatures, glossary hit
rates, speed, model size), the translations (hyp.<lang>), and worst.to_<lang>.txt: the
lowest-scoring sentences of each direction, for a person to read. --hyp-to-other and
--hyp-to-en score translations made elsewhere (a yardstick system) instead of translating
with the model.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from pathlib import Path

import numpy as np
import sacrebleu

from lightmt.glossary import term_found
from lightmt.translate import Translator

PUNCTUATION = ".,;:!?\"'()[]{}«»“”‘’"


def read_lines(path: str | Path) -> list[str]:
    return Path(path).read_text(encoding="utf-8-sig").rstrip("\n").split("\n")


def score(hyps: list[str], refs: list[str], rules: dict) -> dict:
    chrf = sacrebleu.metrics.CHRF()
    bleu = sacrebleu.metrics.BLEU(tokenize=rules["bleu_tokenize"])
    c, b = chrf.corpus_score(hyps, [refs]), bleu.corpus_score(hyps, [refs])
    return {"chrf": round(c.score, 2), "bleu": round(b.score, 2),
            "chrf_signature": str(chrf.get_signature()),
            "bleu_signature": str(bleu.get_signature())}


def worst(srcs, hyps, refs, n=20) -> list[tuple[float, str, str, str]]:
    chrf = sacrebleu.metrics.CHRF()
    scored = [(chrf.sentence_score(h, [r]).score, s, r, h)
              for s, h, r in zip(srcs, hyps, refs, strict=True)]
    return sorted(scored)[:n]


def sample_term(ref: str, rules: dict, rng: np.random.Generator, pieces=None) -> str | None:
    """A phrase of the reference to use as a test glossary term, shaped like a real one: one
    or two whole words; in languages without spaces one to three whole tokens of the
    reference (`pieces`, its SentencePiece split; tokens follow word-like units there, where
    a random run of characters would often cut through two words), at least two letters of
    the language's script and nothing else."""
    if rules["spaces"]:
        words = [w.strip(PUNCTUATION) for w in ref.split()]
        usable = [i for i, w in enumerate(words) if len(w) >= 3 and not any(c.isdigit() for c in w)]
        if not usable:
            return None
        a = usable[int(rng.integers(0, len(usable)))]
        two = rng.random() < 0.5 and a + 1 in usable  # a second word only if it qualifies
        return " ".join(words[a:a + 2] if two else words[a:a + 1])
    script = re.compile(f"(?:{rules['script']})+")
    if pieces is None:
        pieces = list(ref)
    units = [p.replace("\u2581", "") for p in pieces]
    spans = set()
    for a in range(len(units)):
        for n in (1, 2, 3):  # never across a space: only the first token may start a word
            if a + n <= len(units) and not any(p.startswith("\u2581") for p in pieces[a + 1:a + n]):
                spans.add("".join(units[a:a + n]))
    spans = sorted(t for t in spans if len(t) >= 2 and script.fullmatch(t) and t in ref)
    return spans[int(rng.integers(0, len(spans)))] if spans else None


def glossary_test(t: Translator, srcs, refs, to: str, n: int, seed: int = 0) -> dict:
    """Hit rate of test terms (from held-out references) with and without passing them."""
    rng = np.random.default_rng(seed)
    rules = t.languages[to]
    split = (lambda r: None) if rules["spaces"] else (lambda r: t.sp.encode(r, out_type=str))
    items = [(s, sample_term(r, rules, rng, split(r))) for s, r in zip(srcs, refs, strict=True)]
    items = [(s, term) for s, term in items if term][:n]
    if not items:
        return {"sentences": 0}
    plain = t.translate_many([s for s, _ in items], to)
    marked = t.translate_many([s for s, _ in items], to, terms=[[term] for _, term in items])
    hit_plain = np.mean([term_found(term, p.text, rules) for (_, term), p in zip(items, plain,
                                                                                    strict=True)])
    hit_marked = np.mean([term_found(term, m.text, rules) for (_, term), m in zip(items, marked,
                                                                                     strict=True)])
    return {"sentences": len(items), "hit_rate_with_terms": round(float(hit_marked), 4),
            "hit_rate_without": round(float(hit_plain), 4)}


def speed(t: Translator, english: list[str], other: list[str], n: int) -> dict:
    """Seconds per sentence at batch 1 (tokenization included), for typical 20-30-word
    sentences, plus sentences per second when translating many at once."""
    picks = [i for i, e in enumerate(english) if 20 <= len(e.split()) <= 30][:n]
    out = {"sentences": len(picks)}
    if not picks:
        return out
    for src, to in ((english, t.lang), (other, "en")):
        times = []
        for i in picks:
            start = time.perf_counter()
            t.translate(src[i], to)
            times.append(time.perf_counter() - start)
        q = statistics.quantiles(times, n=20) if len(times) > 1 else [times[0]] * 19
        start = time.perf_counter()
        t.translate_many([src[i] for i in picks], to)
        out[f"to_{to}"] = {"p50_s": round(statistics.median(times), 4), "p95_s": round(q[18], 4),
                           "batch_sentences_per_s":
                               round(len(picks) / (time.perf_counter() - start), 1)}
    return out


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="python -m lightmt.evaluate", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, help="exported model folder")
    p.add_argument("--english", required=True, help="test sentences in English")
    p.add_argument("--other", required=True, help="the same sentences in the other language")
    p.add_argument("--out", required=True, help="folder for scores and translations")
    p.add_argument("--hyp-to-other", help="score this file instead of translating English")
    p.add_argument("--hyp-to-en", help="score this file instead of translating into English")
    p.add_argument("--glossary-test", type=int, default=0, help="sentences per direction")
    p.add_argument("--speed", type=int, default=0, help="sentences for the speed test")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t = Translator(args.model, threads=args.threads)
    english, other = read_lines(args.english), read_lines(args.other)
    if len(english) != len(other):
        raise SystemExit("the two test files have different numbers of lines")
    result: dict = {"model": str(args.model), "test": [args.english, args.other],
                    "sentences": len(english)}
    for src, ref, to, hyp_file in ((english, other, t.lang, args.hyp_to_other),
                                   (other, english, "en", args.hyp_to_en)):
        name = f"to_{to}"
        if hyp_file:
            hyps = read_lines(hyp_file)
        else:
            hyps = [r.text for r in t.translate_many(src, to)]
            (out / f"hyp.{to}").write_text("\n".join(hyps) + "\n", encoding="utf-8")
        result[name] = score(hyps, ref, t.languages[to])
        with open(out / f"worst.{name}.txt", "w", encoding="utf-8") as fh:
            for s, source, r, h in worst(src, hyps, ref):
                fh.write(f"chrF {s:.1f}\n  source:    {source}\n  reference: {r}\n"
                         f"  output:    {h}\n\n")
        if args.glossary_test and not hyp_file:
            result[name]["glossary"] = glossary_test(t, src, ref, to, args.glossary_test)
    if args.speed:
        result["speed"] = speed(t, english, other, args.speed)
    result["model_mb"] = round(sum(f.stat().st_size for f in Path(args.model).iterdir())
                               / 1e6, 1)
    (out / "scores.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return result


if __name__ == "__main__":
    main()
