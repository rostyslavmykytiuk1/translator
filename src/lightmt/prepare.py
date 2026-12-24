"""Turn sentence pairs into training data (PLAN.md section 4.1).

    python -m lightmt.prepare --config configs/base.yaml configs/xx.yaml

Steps, each counted in report.txt: cleaning; deduplication on each side; development and
test sets plus removal of training pairs that repeat them (or a benchmark); script check;
tokenizer training; length and length-ratio limits. Files are streamed, so tens of millions
of pairs need little memory. Output folder (data.out_dir):

    spm.model              the tokenizer
    train.{en,<lang>}.bin  token ids of every training sentence (uint16), with .off offsets
    train.rows.npy         the training pairs to use (repeated by corpus weight)
    dev.*, test.*          held-out pairs as text, one sentence per line
    stats.json, report.txt counts of every step
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import re
import shutil
import time
from array import array
from collections import Counter
from itertools import zip_longest
from pathlib import Path

import numpy as np

from lightmt.config import Config, config_to_yaml, load_config, vocab_for_pairs
from lightmt.text import PLACEHOLDERS, clean, dedup_key, has_special, script_ratio, shared_strings
from lightmt.tokenizer import Tokenizer, train_tokenizer

CHUNK = 20_000


class PrepareError(RuntimeError):
    pass


def _open(path: str):
    # newline="\n": only \n ends a line, so a stray \r inside a sentence cannot shift one
    # file against the other
    # utf-8-sig: a file saved "UTF-8 with BOM" reads the same as plain UTF-8
    return open(path, encoding="utf-8-sig", errors="replace", newline="\n")


def read_pairs(corpus):
    """Yield (english, other, document id) from two line-aligned files or one TSV file."""
    count = 0
    if corpus.tsv:
        with _open(corpus.tsv) as fh:
            for n, line in enumerate(fh, 1):
                parts = line.rstrip("\r\n").split("\t")
                if not line.strip():
                    parts = ["", ""]  # a blank line: counted as an empty pair, like two files
                if len(parts) < 2:
                    raise PrepareError(f"{corpus.tsv} line {n}: expected english<TAB>other")
                yield parts[0], parts[1], parts[2] if len(parts) > 2 else ""
                count += 1
                if corpus.limit and count >= corpus.limit:
                    return
        return
    with _open(corpus.english) as fa, _open(corpus.other) as fb:
        for a, b in zip_longest(fa, fb):
            if a is None or b is None:
                raise PrepareError(f"{corpus.english} and {corpus.other} have different numbers "
                                   "of lines: each line must hold the translation of the other")
            yield a.rstrip("\r\n"), b.rstrip("\r\n"), ""
            count += 1
            if corpus.limit and count >= corpus.limit:
                return


def key_hash(text: str) -> int:
    return int.from_bytes(hashlib.blake2b(dedup_key(text).encode(), digest_size=8).digest(),
                          "little")


def first_occurrences(h: np.ndarray) -> np.ndarray:
    """True where a hash appears for the first time."""
    if len(h) == 0:
        return np.zeros(0, bool)
    _, first, inverse = np.unique(h, return_index=True, return_inverse=True)
    return first[inverse] == np.arange(len(h))


def pick_held_out(candidates: np.ndarray, docs: list[str] | None, n_dev: int, n_test: int,
                  rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Development and test pairs: whole documents when IDs exist, else random pairs."""
    if not docs:
        chosen = rng.permutation(candidates)
        return np.sort(chosen[:n_dev]), np.sort(chosen[n_dev:n_dev + n_test])
    by_doc: dict[str, list[int]] = {}
    for i in candidates:
        by_doc.setdefault(docs[i] or f"#{i}", []).append(int(i))
    order = rng.permutation(len(by_doc))
    groups = list(by_doc.values())
    dev, test = [], []
    for k in order:  # whole documents; one larger than what both sets still need is skipped
        g = groups[k]
        if len(dev) + len(g) <= n_dev:
            dev.extend(g)
        elif len(test) + len(g) <= n_test:
            test.extend(g)
        if len(dev) >= n_dev and len(test) >= n_test:
            break
    return np.array(sorted(dev), dtype=np.int64), np.array(sorted(test), dtype=np.int64)


def add_placeholders(en: str, xx: str, rng: np.random.Generator) -> tuple[str, str]:
    """Replace up to three strings shared by both sides with the same placeholders, numbered
    at random so the model learns every placeholder."""
    shared = shared_strings(en, xx)[:3]
    if not shared:
        return en, xx
    numbers = rng.choice(len(PLACEHOLDERS), size=len(shared), replace=False)
    for s, k in zip(sorted(shared, key=len, reverse=True), numbers, strict=True):
        pattern = re.compile(r"(?<![A-Za-z0-9])" + re.escape(s) + r"(?![A-Za-z0-9])")
        if pattern.search(en) and pattern.search(xx):  # a longer string may have taken it
            en, xx = pattern.sub(PLACEHOLDERS[k], en), pattern.sub(PLACEHOLDERS[k], xx)
    return en, xx


_rules = None


def _init_worker(rules) -> None:
    global _rules
    _rules = rules


def _chunks(corpora):
    # heavier corpora first: deduplication keeps the first copy of a pair, and so its weight
    for ci in sorted(range(len(corpora)), key=lambda i: -corpora[i].weight):
        corpus = corpora[ci]
        chunk = []
        for pair in read_pairs(corpus):
            chunk.append(pair)
            if len(chunk) >= CHUNK:
                yield ci, chunk
                chunk = []
        if chunk:
            yield ci, chunk


def _clean_chunk(job):
    """Clean one chunk of pairs: the kept lines, their key hashes and the drop counts."""
    ci, pairs = job
    scripts, min_en, min_xx, lang = _rules
    lines, h_en, h_xx, docs, counts = [], [], [], [], Counter()
    for en, xx, doc in pairs:
        counts["read"] += 1
        en, xx = clean(en), clean(xx)
        if not en or not xx:
            counts["dropped: empty side"] += 1
        elif en == xx:
            counts["dropped: both sides identical"] += 1
        elif has_special(en) or has_special(xx):
            counts["dropped: contains a special token"] += 1
        elif script_ratio(en, scripts["en"]) < min_en:
            counts["dropped: English side fails the script check"] += 1
        elif script_ratio(xx, scripts[lang]) < min_xx:
            counts[f"dropped: {lang} side fails the script check"] += 1
        else:
            lines.append(f"{en}\t{xx}\n")
            h_en.append(key_hash(en))
            h_xx.append(key_hash(xx))
            docs.append(doc)
    return lines, h_en, h_xx, ci, docs, counts


def prepare(cfg: Config, out_dir: str | Path | None = None, seed: int = 1234) -> dict:
    out = Path(out_dir or cfg.data.out_dir)
    lang = cfg.lang
    if not cfg.data.corpora:
        raise PrepareError("no corpora configured: set data.corpora (see configs/xx.yaml)")
    out.mkdir(parents=True, exist_ok=True)
    work = out / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()
    threads = cfg.data.threads or min(32, len(os.sched_getaffinity(0)))
    rng = np.random.default_rng(seed)
    started = time.time()
    scripts = {c: re.compile(cfg.languages[c].script) for c in ("en", lang)}
    counts: Counter = Counter()

    # 1. basic cleaning and the script check, in parallel, into one cleaned file
    h_en, h_xx, corpus_of, docs = array("Q"), array("Q"), array("h"), []
    rules = (scripts, cfg.languages["en"].min_script_ratio, cfg.languages[lang].min_script_ratio,
             lang)
    with open(work / "clean.tsv", "w", encoding="utf-8") as fh, \
            multiprocessing.get_context("spawn").Pool(  # fork can deadlock with threads
                threads, initializer=_init_worker, initargs=(rules,)) as pool:
        for lines, he, hx, ci, dc, cnt in pool.imap(_clean_chunk, _chunks(cfg.data.corpora)):
            fh.write("".join(lines))
            h_en.extend(he)
            h_xx.extend(hx)
            corpus_of.extend([ci] * len(lines))
            docs.extend(dc)
            counts.update(cnt)
    n = len(h_en)
    h_en, h_xx = np.frombuffer(h_en, np.uint64), np.frombuffer(h_xx, np.uint64)
    corpus_of = np.frombuffer(corpus_of, np.int16)
    if not any(docs):
        docs = None
    counts["after cleaning"] = n

    # 2. deduplication on each side separately
    unique = first_occurrences(h_en) & first_occurrences(h_xx)
    counts["dropped: duplicate"] = int(n - unique.sum())

    # 3. held-out sets, then leakage removal
    candidates = np.flatnonzero(unique)
    own_dev = bool(cfg.data.dev_english)
    n_dev = 0 if own_dev else cfg.data.dev_size
    if len(candidates) < n_dev + cfg.data.test_size + 10:
        raise PrepareError(f"only {len(candidates)} unique pairs: fewer than the development "
                           "and test sets need (data.dev_size, data.test_size)")
    dev, test = pick_held_out(candidates, docs, n_dev, cfg.data.test_size, rng)
    short = n_dev + cfg.data.test_size - len(dev) - len(test)
    if short > 0:  # whole documents only: some were too large to fit
        counts["held-out pairs missing: documents too large for the sets"] = short
    held = set(h_en[dev].tolist()) | set(h_xx[dev].tolist())
    held |= set(h_en[test].tolist()) | set(h_xx[test].tolist())
    exclude = list(cfg.data.exclude)
    if own_dev:
        exclude += [cfg.data.dev_english, cfg.data.dev_other]
    for path in exclude:  # benchmark and development sentences, in either language
        with _open(path) as fh:
            held |= {key_hash(clean(line)) for line in fh if line.strip()}
    held_arr = np.fromiter(held, np.uint64, len(held))
    train = unique.copy()
    train[dev] = train[test] = False
    leaked = train & (np.isin(h_en, held_arr) | np.isin(h_xx, held_arr))
    train &= ~leaked
    counts["dropped: repeats a development, test or benchmark sentence"] = int(leaked.sum())
    del h_en, h_xx
    n_pairs = int(train.sum())
    counts["training pairs before length limits"] = n_pairs

    # held-out text files and the tokenizer sample, in one pass over the cleaned file
    train_ids = np.flatnonzero(train)
    sample = set(rng.choice(train_ids, size=min(len(train_ids), cfg.data.tokenizer_sample),
                            replace=False).tolist())
    dev_set, test_set = set(dev.tolist()), set(test.tolist())
    files = {name: open(path, "w", encoding="utf-8") for name, path in [
        ("dev.en", out / "dev.en"), ("dev.xx", out / f"dev.{lang}"),
        ("test.en", out / "test.en"), ("test.xx", out / f"test.{lang}"),
        ("sample.en", work / "sample.en"), ("sample.xx", work / f"sample.{lang}")]}
    with open(work / "clean.tsv", encoding="utf-8", newline="\n") as fh:
        for i, line in enumerate(fh):
            if i in dev_set or i in test_set or i in sample:
                en, xx = line.rstrip("\n").split("\t")
                part = "dev" if i in dev_set else "test" if i in test_set else "sample"
                files[f"{part}.en"].write(en + "\n")
                files[f"{part}.xx"].write(xx + "\n")
    if own_dev:  # replaces the (empty) sampled development set
        files["dev.en"].close()
        files["dev.xx"].close()
        dev_pairs = list(read_pairs(type(cfg.data.corpora[0])(english=cfg.data.dev_english,
                                                              other=cfg.data.dev_other)))
        files["dev.en"] = open(out / "dev.en", "w", encoding="utf-8")
        files["dev.xx"] = open(out / f"dev.{lang}", "w", encoding="utf-8")
        for en, xx, _ in dev_pairs:
            files["dev.en"].write(clean(en) + "\n")
            files["dev.xx"].write(clean(xx) + "\n")
    for f in files.values():
        f.close()

    # 4. tokenizer
    vocab_size = cfg.data.vocab_size or vocab_for_pairs(n_pairs)
    train_tokenizer([work / "sample.en", work / f"sample.{lang}"], out / "spm", vocab_size, lang,
                    cfg.data.character_coverage, threads,
                    hard_vocab_limit=n_pairs >= 100_000)
    tok = Tokenizer(out / "spm.model")
    if len(tok) > 65535:
        raise PrepareError("vocabularies over 65,535 pieces are not supported")
    held_sizes = {}
    for part in ("dev", "test"):  # held-out pairs get the same length limit as training pairs
        files_ = [out / f"{part}.en", out / f"{part}.{lang}"]
        en_lines, xx_lines = (f.read_text(encoding="utf-8").split("\n")[:-1] for f in files_)
        keep_ = [k for k, (a, b) in enumerate(zip(en_lines, xx_lines, strict=True))
                 if max(len(tok.encode(a)), len(tok.encode(b))) <= cfg.data.max_tokens]
        if len(keep_) < len(en_lines):
            counts[f"dropped from the {part} set: longer than {cfg.data.max_tokens} tokens"] = \
                len(en_lines) - len(keep_)
            for f, lines_ in zip(files_, (en_lines, xx_lines), strict=True):
                f.write_text("".join(lines_[k] + "\n" for k in keep_), encoding="utf-8")
        held_sizes[part] = len(keep_)

    # 5. encode the training pairs (some with placeholders), then length and ratio limits
    lengths = {"en": array("i"), lang: array("i")}
    bins = {c: open(out / f"train.{c}.bin", "wb") for c in ("en", lang)}
    rows_corpus = array("h")
    batch: list[tuple[str, str]] = []

    def flush():
        for side, c in ((0, "en"), (1, lang)):
            ids = tok.encode([p[side] for p in batch], threads=threads)
            lengths[c].extend(len(x) for x in ids)
            bins[c].write(np.fromiter((t for x in ids for t in x), np.uint16).tobytes())
        batch.clear()

    with open(work / "clean.tsv", encoding="utf-8", newline="\n") as fh:
        for i, line in enumerate(fh):
            if not train[i]:
                continue
            en, xx = line.rstrip("\n").split("\t")
            if rng.random() < cfg.data.placeholder_fraction:
                en, xx = add_placeholders(en, xx, rng)
            batch.append((en, xx))
            rows_corpus.append(int(corpus_of[i]))
            if len(batch) >= CHUNK:
                flush()
    if batch:
        flush()
    for f in bins.values():
        f.close()
    for c in ("en", lang):
        np.save(out / f"train.{c}.off.npy",
                np.concatenate([[0], np.cumsum(lengths[c], dtype=np.int64)]))
    len_en, len_xx = np.array(lengths["en"]), np.array(lengths[lang])
    fits = (len_en <= cfg.data.max_tokens) & (len_xx <= cfg.data.max_tokens)
    counts[f"dropped: longer than {cfg.data.max_tokens} tokens"] = int((~fits).sum())
    log_ratio = np.log(np.maximum(len_xx, 1) / np.maximum(len_en, 1))
    median = float(np.median(log_ratio[fits])) if fits.any() else 0.0
    in_ratio = np.abs(log_ratio - median) <= np.log(cfg.data.max_ratio)
    counts["dropped: length ratio far from the median"] = int((fits & ~in_ratio).sum())
    keep = np.flatnonzero(fits & in_ratio)
    counts["training pairs"] = len(keep)
    corpus_weight = np.array([c.weight for c in cfg.data.corpora], np.int64)
    weights = corpus_weight[np.frombuffer(rows_corpus, np.int16)]
    rows = np.repeat(keep, weights[keep]) if len(keep) else keep
    np.save(out / "train.rows.npy", rows.astype(np.int64))
    shutil.rmtree(work)

    stats = {
        "lang": lang,
        "train_pairs": len(keep),
        "train_rows": len(rows),
        "dev_pairs": held_sizes["dev"],
        "test_pairs": held_sizes["test"],
        "vocab_size": len(tok),
        "median_length_ratio": round(float(np.exp(median)), 3),
        "tokens": {"en": int(len_en[keep].sum()), lang: int(len_xx[keep].sum())},
        "counts": dict(counts),
        "seconds": round(time.time() - started, 1),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    (out / "config.yaml").write_text(config_to_yaml(cfg))
    (out / "report.txt").write_text(format_report(stats))
    return stats


def format_report(stats: dict) -> str:
    lines = ["Data preparation report", ""]
    width = max(len(k) for k in stats["counts"])
    for key, value in stats["counts"].items():
        lines.append(f"  {key:<{width}}  {value:>12,}")
    lines += ["",
              f"  training pairs used: {stats['train_pairs']:,} "
              f"({stats['train_rows']:,} with corpus weights)",
              f"  development / test pairs: {stats['dev_pairs']:,} / {stats['test_pairs']:,}",
              f"  vocabulary: {stats['vocab_size']:,} pieces",
              f"  median length ratio ({stats['lang']} / English tokens): "
              f"{stats['median_length_ratio']}",
              "  tokens: " + ", ".join(f"{k} {v:,}" for k, v in stats["tokens"].items()),
              f"  time: {stats['seconds'] / 60:.1f} min", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m lightmt.prepare", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    p.add_argument("--set", nargs="*", default=[], help="overrides such as data.out_dir=...")
    args = p.parse_args(argv)
    cfg = load_config(*args.config, overrides=args.set)
    stats = prepare(cfg)
    print(format_report(stats))


if __name__ == "__main__":
    main()
