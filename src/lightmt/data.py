"""Training batches from prepared data (lightmt.prepare).

Every pair trains both directions: example 2k is pair rows[k] English -> other, example
2k+1 the reverse. The source starts with the target tag (<2xx> or <2en>); about 15% of
examples also get glossary terms: random phrases from the reference translation appended
after <term> marks (PLAN.md section 4.6). Batches hold examples of similar length, up to
max_tokens tokens with padding, in a random order that depends only on the seed and the
epoch, so a resumed run sees exactly the batches an uninterrupted one would.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import torch

from lightmt.text import TERM, tag
from lightmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer

_WORD_CHAR = re.compile(r"\w")


class PreparedData:
    """Token ids of the training pairs, read from memory-mapped files."""

    def __init__(self, data_dir: str | Path):
        d = Path(data_dir)
        self.dir = d
        self.stats = json.loads((d / "stats.json").read_text())
        self.lang = self.stats["lang"]
        self.ids, self.off = {}, {}
        for c in ("en", self.lang):
            self.off[c] = np.load(d / f"train.{c}.off.npy")
            size = int(self.off[c][-1])
            self.ids[c] = (np.memmap(d / f"train.{c}.bin", dtype=np.uint16, mode="r", shape=(size,))
                           if size else np.zeros(0, np.uint16))
        self.rows = np.load(d / "train.rows.npy")
        self.lengths = {c: np.diff(self.off[c]).astype(np.int32) for c in self.off}

    def sentence(self, lang: str, pair: int) -> list[int]:
        a, b = self.off[lang][pair], self.off[lang][pair + 1]
        return self.ids[lang][a:b].astype(np.int64).tolist()


TERM_ROOM = 8  # source tokens planned for glossary terms in every example


def example_sizes(data: PreparedData, term_room: int = TERM_ROOM) -> np.ndarray:
    """Planned padded size of every example: the longer of the source (+ tag, end and room
    for terms) and the target (+ end). Terms are only added where they fit this plan, so a
    batch never grows past max_tokens."""
    en = data.lengths["en"][data.rows]
    xx = data.lengths[data.lang][data.rows]
    sizes = np.empty(2 * len(data.rows), np.int32)
    sizes[0::2] = np.maximum(en + 2 + term_room, xx + 1)
    sizes[1::2] = np.maximum(xx + 2 + term_room, en + 1)
    return sizes


def make_batches(sizes: np.ndarray, max_tokens: int, seed: int, epoch: int) -> list[np.ndarray]:
    """Group examples of similar size so that sentences x longest size <= max_tokens."""
    rng = np.random.default_rng([seed, epoch])
    order = np.lexsort((rng.random(len(sizes)), sizes))  # by size, ties in random order
    s = sizes[order]
    batches, i, n = [], 0, len(order)
    while i < n:
        j = min(n, i + max(1, max_tokens // int(s[i])))
        while j - i > 1 and (j - i) * int(s[j - 1]) > max_tokens:
            j = i + max(1, max_tokens // int(s[j - 1]))
        batches.append(order[i:j])
        i = j
    return [batches[k] for k in rng.permutation(len(batches))]


class TermSampler:
    """Random phrases of a target sentence, used as glossary terms during training."""

    def __init__(self, tok: Tokenizer, cfg, languages: dict):
        self.tok, self.cfg = tok, cfg
        self.word_start = np.array(tok.word_starts())
        self.spaces = {c: languages[c].spaces for c in languages}
        self.word_forms = {c: languages[c].word_forms for c in languages}
        self.special = set(range(4)) | {tok.piece_id(p) for p in tok.vocab if p.startswith("<")
                                        and p.endswith(">") and len(p) > 2}

    def sample(self, tgt: list[int], lang: str, rng: np.random.Generator) -> list[list[int]]:
        if not tgt:
            return []
        cfg, terms = self.cfg, []
        if self.spaces[lang]:
            starts = [i for i, t in enumerate(tgt) if self.word_start[t]] or [0]
            bounds = starts + [len(tgt)]
            units = len(starts)
        else:
            bounds = list(range(len(tgt) + 1))
            units = len(tgt)
        for _ in range(int(rng.integers(1, cfg.max_terms + 1))):
            n = int(rng.integers(1, cfg.max_words + 1))
            a = int(rng.integers(0, units))
            span = tgt[bounds[a]:bounds[min(units, a + n)]]
            if any(t in self.special for t in span):
                continue
            text = self.tok.decode(span).strip()
            if not _WORD_CHAR.search(text):
                continue
            if self.word_forms[lang] and rng.random() < cfg.cut_fraction:
                words = text.split()
                if len(words[-1]) >= 5:  # teach that a term may be a base form to adapt
                    words[-1] = words[-1][: -int(rng.integers(1, 3))]
                    text = " ".join(words)
            ids = self.tok.encode(text)
            if ids and ids not in terms:
                terms.append(ids)
        return terms


class BatchDataset(torch.utils.data.Dataset):
    """Item b is batch b of one epoch, already padded: (src, tgt_in, tgt_out)."""

    def __init__(self, data: PreparedData, batches: list[np.ndarray], sizes: np.ndarray,
                 spm_file: Path, term_cfg, languages: dict, seed: int, epoch: int):
        self.data, self.batches, self.sizes = data, batches, sizes
        self.spm_file, self.term_cfg, self.languages = spm_file, term_cfg, languages
        self.seed, self.epoch = seed, epoch
        self._sampler = None  # built in each worker process

    def __len__(self) -> int:
        return len(self.batches)

    def __getitem__(self, b: int):
        if self._sampler is None:
            tok = Tokenizer(self.spm_file)
            self._sampler = TermSampler(tok, self.term_cfg, self.languages)
            self._tags = {c: tok.piece_id(tag(c)) for c in ("en", self.data.lang)}
            self._term = tok.piece_id(TERM)
        rng = np.random.default_rng([self.seed, self.epoch, b])
        lang = self.data.lang
        budget = int(self.sizes[self.batches[b]].max())  # the batch's planned length
        srcs, tgts = [], []
        for k in self.batches[b].tolist():
            pair = int(self.data.rows[k // 2])
            src_lang, tgt_lang = ("en", lang) if k % 2 == 0 else (lang, "en")
            src = self.data.sentence(src_lang, pair)
            tgt = self.data.sentence(tgt_lang, pair)
            seq = [self._tags[tgt_lang]] + src
            if rng.random() < self.term_cfg.fraction:
                for term in self._sampler.sample(tgt, tgt_lang, rng):
                    if len(seq) + len(term) + 2 <= budget:  # mark, term, final </s>
                        seq += [self._term] + term
            srcs.append(seq + [EOS_ID])
            tgts.append(tgt)
        return collate(srcs, tgts)


def collate(srcs: list[list[int]], tgts: list[list[int]]):
    """Pad to tensors: source, decoder input (<s> + target), decoder output (target + </s>)."""
    b = len(srcs)
    s_len = max(len(s) for s in srcs)
    t_len = max(len(t) for t in tgts) + 1
    src = torch.full((b, s_len), PAD_ID, dtype=torch.long)
    tgt_in = torch.full((b, t_len), PAD_ID, dtype=torch.long)
    tgt_out = torch.full((b, t_len), PAD_ID, dtype=torch.long)
    for i, (s, t) in enumerate(zip(srcs, tgts, strict=True)):
        src[i, : len(s)] = torch.tensor(s)
        tgt_in[i, : len(t) + 1] = torch.tensor([BOS_ID] + t)
        tgt_out[i, : len(t) + 1] = torch.tensor(t + [EOS_ID])
    return src, tgt_in, tgt_out
