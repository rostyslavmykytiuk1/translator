"""A toy English <-> Chinese corpus (one Chinese character per English word) and a tiny
model config, for the tests and the self-tests: everything runs on a CPU in seconds."""

from __future__ import annotations

import random
from pathlib import Path

from lightmt.config import load_config

WORDS = ("cat dog bird fish tree house river stone cloud rain sun moon star book door window "
         "red blue green small big old new fast slow eats sees likes has finds").split()
CHARS = "猫狗鸟鱼树房河石云雨日月星书门窗红蓝绿小大老新快慢吃看爱有找"
assert len(WORDS) == len(CHARS)


def toy_pairs(n: int, seed: int = 0, min_words: int = 3, max_words: int = 6):
    rng = random.Random(seed)
    seen, pairs = set(), []
    while len(pairs) < n:
        k = rng.randint(min_words, max_words)
        idx = [rng.randrange(len(WORDS)) for _ in range(k)]
        if tuple(idx) in seen:
            continue
        seen.add(tuple(idx))
        en = " ".join(WORDS[i] for i in idx).capitalize() + "."
        zh = "".join(CHARS[i] for i in idx) + "。"
        pairs.append((en, zh))
    return pairs


def write_corpus(folder: Path, pairs, name: str = "toy") -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    en, zh = folder / f"{name}.en", folder / f"{name}.zh"
    en.write_text("".join(p[0] + "\n" for p in pairs), encoding="utf-8")
    zh.write_text("".join(p[1] + "\n" for p in pairs), encoding="utf-8")
    return en, zh


def toy_config(root: Path, tmp: Path, en: Path, zh: Path, **overrides):
    """<root>/configs/base.yaml + zh.yaml, made tiny: a 2/1-layer model, small batches."""
    sets = {
        "data.out_dir": str(tmp / "data"), "data.dev_size": 20, "data.test_size": 20,
        "data.max_tokens": 64, "data.vocab_size": 400, "data.tokenizer_sample": 100000,
        "data.threads": 2, "data.exclude": "[]", "data.dev_english": '""',
        "data.dev_other": '""',
        "model.size": "small", "model.enc_layers": 2, "model.dec_layers": 1,
        "model.d_model": 64, "model.ff": 128, "model.heads": 2, "model.dropout": 0.0,
        "model.max_positions": 128,
        "train.out_dir": str(tmp / "runs"), "train.run_name": "toy", "train.max_tokens": 800,
        "train.accum": 1, "train.lr": 0.003, "train.warmup": 50, "train.max_updates": 300,
        "train.eval_every": 100, "train.num_workers": 0, "train.dev_sentences": 20,
        "train.log_every": 50, "train.keep_last": 2,
    }
    sets["data.corpora"] = f"[{{english: {en}, other: {zh}}}]"
    sets.update(overrides)
    return load_config(root / "configs/base.yaml", root / "configs/zh.yaml",
                       overrides=[f"{k}={v}" for k, v in sets.items()])
