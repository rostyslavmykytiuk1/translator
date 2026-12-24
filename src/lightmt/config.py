"""Configuration.

Every setting lives in a dataclass below. A run's config is built in layers: the dataclass
defaults, then YAML files (configs/base.yaml, then a language file such as configs/xx.yaml),
then command-line overrides such as ``train.max_tokens=4000``. The merged result is
validated and saved with the prepared data and with every training run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from omegaconf import OmegaConf

PRECISIONS = ("fp32", "bf16")  # bf16 applies on GPUs that support it; the CPU runs in fp32
SIZE_NAMES = ("auto", "small", "base", "large")

# Model sizes (PLAN.md section 5). "auto" picks one from the number of training pairs.
SIZES = {
    "small": dict(enc_layers=6, dec_layers=2, d_model=256, ff=1024, heads=4, dropout=0.3),
    "base": dict(enc_layers=10, dec_layers=3, d_model=512, ff=2048, heads=8, dropout=0.1),
    "large": dict(enc_layers=12, dec_layers=4, d_model=768, ff=3072, heads=12, dropout=0.1),
}


def size_for_pairs(n_pairs: int) -> str:
    if n_pairs < 500_000:
        return "small"
    return "base" if n_pairs <= 5_000_000 else "large"


def vocab_for_pairs(n_pairs: int) -> int:
    if n_pairs < 200_000:
        return 8000
    return 16000 if n_pairs < 500_000 else 32000


def updates_for_size(size: str) -> int:
    return 200_000 if size == "large" else 100_000


@dataclass
class LanguageConfig:
    """Text rules of one language. Nothing language-specific is built into the code."""

    script: str = ""  # regex character class of the language's letters, e.g. "[A-Za-z]"
    min_script_ratio: float = 0.5  # share of a sentence's letters that must match `script`
    spaces: bool = True  # words are separated by spaces (False for Chinese, Japanese, Thai)
    sentence_end: str = ".!?"  # characters that can end a sentence
    abbreviations: list[str] = field(default_factory=list)  # "Dr." etc. never end a sentence
    word_forms: bool = False  # words change form (endings): glossary terms may adapt
    bleu_tokenize: str = "13a"  # sacreBLEU tokenizer for scores into this language


def _english() -> LanguageConfig:
    return LanguageConfig(
        script="[A-Za-z]", spaces=True, sentence_end=".!?", word_forms=True,
        abbreviations=["Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Sr.", "Jr.", "St.", "vs.",
                       "etc.", "e.g.", "i.e.", "Inc.", "Ltd.", "Co.", "Corp.", "No.", "Nos.",
                       "Fig.", "Vol.", "pp.", "Art.", "Jan.", "Feb.", "Mar.", "Apr.", "Jun.",
                       "Jul.", "Aug.", "Sep.", "Sept.", "Oct.", "Nov.", "Dec.", "U.S.",
                       "U.K.", "a.m.", "p.m."],
        bleu_tokenize="13a")


@dataclass
class CorpusConfig:
    """One source of sentence pairs: two line-aligned files, or one TSV file."""

    english: str = ""  # one English sentence per line
    other: str = ""  # the matching sentence in the other language, same line number
    tsv: str = ""  # instead of the two files: english<TAB>other[<TAB>document id]
    weight: int = 1  # how many times each pair is seen per pass (2 = twice as important)
    limit: int = 0  # use only the first `limit` pairs (0 = all)


@dataclass
class DataConfig:
    corpora: list[CorpusConfig] = field(default_factory=list)
    out_dir: str = "data/prepared"
    dev_size: int = 2000  # pairs held out to choose snapshots
    # instead, your own development set: two line-aligned files (never trained on)
    dev_english: str = ""
    dev_other: str = ""
    test_size: int = 2000  # pairs held out for the final score
    exclude: list[str] = field(default_factory=list)  # files of sentences never trained on
    max_tokens: int = 250  # longer sentences (in tokens) are dropped
    max_ratio: float = 3.0  # token-length ratio limit, relative to the corpus median
    placeholder_fraction: float = 0.1  # pairs with a shared name or code that get placeholders
    vocab_size: int = 0  # 0 = from the number of pairs (8k, 16k or 32k)
    tokenizer_sample: int = 1_000_000  # sentences per language to train the tokenizer on
    character_coverage: float = 0.9995
    threads: int = 0  # 0 = all cores


@dataclass
class ModelConfig:
    size: str = "auto"  # auto, small, base or large (PLAN.md section 5)
    # Any value set here replaces the one from the size table.
    enc_layers: int | None = None
    dec_layers: int | None = None
    d_model: int | None = None
    ff: int | None = None
    heads: int | None = None
    dropout: float | None = None
    max_positions: int = 1024


@dataclass
class TermConfig:
    """Glossary terms taught at training time (PLAN.md section 4.6)."""

    fraction: float = 0.15  # share of training examples that get terms
    max_terms: int = 3
    max_words: int = 3  # words per term (tokens, in languages without spaces)
    cut_fraction: float = 0.3  # word_forms targets: terms whose last word loses 1-2 letters


@dataclass
class TrainConfig:
    run_name: str = "default"
    out_dir: str = "runs"
    seed: int = 1234
    # Each update sees about max_tokens * accum tokens (25,000 by default). Lower
    # max_tokens and raise accum on a smaller GPU; the result stays the same.
    max_tokens: int = 6250  # per batch: sentences x longest sentence, padding included
    accum: int = 4  # batches per update
    lr: float = 5e-4
    warmup: int = 4000
    weight_decay: float = 0.0
    grad_clip: float = 1.0
    label_smoothing: float = 0.1
    max_updates: int = 0  # 0 = from the model size (100,000; 200,000 for large)
    eval_every: int = 2000
    patience: int = 10  # stop after this many evaluations without a better dev chrF
    keep_last: int = 5  # snapshots averaged at the end
    dev_sentences: int = 500  # per direction, translated at every evaluation
    precision: str = "bf16"
    num_workers: int = 4
    log_every: int = 100


@dataclass
class Config:
    lang: str = "xx"  # code of the other language, used in tags (<2xx>) and folder names
    languages: dict[str, LanguageConfig] = field(default_factory=lambda: {"en": _english()})
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    terms: TermConfig = field(default_factory=TermConfig)
    train: TrainConfig = field(default_factory=TrainConfig)


class ConfigError(ValueError):
    """Raised when a merged config holds an impossible combination of settings."""


def validate(cfg: Config) -> Config:
    problems = []
    if not re.fullmatch(r"[a-z]{2,8}", cfg.lang) or cfg.lang == "en":
        problems.append("lang must be 2-8 lowercase letters and not 'en'")
    for code in ("en", cfg.lang):
        if code not in cfg.languages:
            problems.append(f"languages.{code} is missing")
            continue
        lc = cfg.languages[code]
        try:
            re.compile(lc.script)
        except re.error as err:
            problems.append(f"languages.{code}.script is not a valid pattern: {err}")
        if not lc.script:
            problems.append(f"languages.{code}.script must be set")
        if not lc.sentence_end:
            problems.append(f"languages.{code}.sentence_end must list at least one character")
    if cfg.model.size not in SIZE_NAMES:
        problems.append(f"model.size must be one of {SIZE_NAMES}")
    if cfg.train.precision not in PRECISIONS:
        problems.append(f"train.precision must be one of {PRECISIONS}")
    if cfg.train.accum < 1 or cfg.train.max_tokens < cfg.data.max_tokens + 16:
        problems.append("train.accum must be >= 1 and train.max_tokens must exceed "
                        "data.max_tokens + 16, so every sentence fits in a batch")
    if bool(cfg.data.dev_english) != bool(cfg.data.dev_other):
        problems.append("set both data.dev_english and data.dev_other, or neither")
    if cfg.model.max_positions < cfg.data.max_tokens + 16:
        problems.append("model.max_positions must be at least data.max_tokens + 16 (room for "
                        "the tag, the end mark and glossary terms)")
    if cfg.train.keep_last < 1:
        problems.append("train.keep_last must be at least 1")
    for c in cfg.data.corpora:
        two_files = bool(c.english and c.other)
        if not ((c.tsv and not (c.english or c.other)) or (two_files and not c.tsv)):
            problems.append("each corpus needs either tsv, or both english and other")
        if c.weight < 1:
            problems.append("corpus weight must be a whole number >= 1")
    if problems:
        raise ConfigError("; ".join(problems))
    return cfg


def model_dims(cfg: ModelConfig, n_pairs: int) -> tuple[str, dict]:
    """The size name and layer sizes for a run: the table entry, then explicit settings."""
    size = size_for_pairs(n_pairs) if cfg.size == "auto" else cfg.size
    dims = dict(SIZES[size])
    for key in dims:
        value = getattr(cfg, key)
        if value is not None:
            dims[key] = value
    if dims["d_model"] % dims["heads"]:
        raise ConfigError("model.d_model must be divisible by model.heads")
    return size, dims


def load_config(*yaml_paths: str | Path, overrides: list[str] | None = None) -> Config:
    """Merge defaults, YAML files (in order) and dotlist overrides, then validate."""
    merged = OmegaConf.structured(Config)
    for path in yaml_paths:
        merged = OmegaConf.merge(merged, OmegaConf.load(path))
    if overrides:
        merged = OmegaConf.merge(merged, OmegaConf.from_dotlist(list(overrides)))
    cfg = OmegaConf.to_object(merged)
    assert isinstance(cfg, Config)
    return validate(cfg)


def config_to_yaml(cfg: Config) -> str:
    return OmegaConf.to_yaml(OmegaConf.structured(cfg))


def config_from_yaml(text: str) -> Config:
    merged = OmegaConf.merge(OmegaConf.structured(Config), OmegaConf.create(text))
    return validate(OmegaConf.to_object(merged))
