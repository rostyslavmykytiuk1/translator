"""SentencePiece tokenizer shared by both languages (PLAN.md section 4.2)."""

from __future__ import annotations

from pathlib import Path

import sentencepiece as spm

from lightmt.text import BOS, EOS, PAD, PLACEHOLDERS, TERM, UNK, tag

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3


def special_symbols(lang: str) -> list[str]:
    """Symbols that are always one token: the two target tags, the term mark, placeholders."""
    return [tag("en"), tag(lang), TERM, *PLACEHOLDERS]


def train_tokenizer(inputs: list[Path], model_prefix: Path, vocab_size: int, lang: str,
                    character_coverage: float = 0.9995, threads: int = 4,
                    sample_size: int = 0, hard_vocab_limit: bool = True) -> Path:
    """Train a unigram model on the given text files (one sentence per line)."""
    spm.SentencePieceTrainer.train(
        input=[str(p) for p in inputs],
        model_prefix=str(model_prefix),
        model_type="unigram",
        vocab_size=vocab_size,
        character_coverage=character_coverage,
        normalization_rule_name="identity",  # text is already NFC; keep full-width marks
        byte_fallback=True,  # rare characters become bytes, never <unk>
        split_digits=True,
        user_defined_symbols=special_symbols(lang),
        pad_id=PAD_ID, unk_id=UNK_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        pad_piece=PAD, unk_piece=UNK, bos_piece=BOS, eos_piece=EOS,
        input_sentence_size=sample_size,
        shuffle_input_sentence=True,
        num_threads=threads,
        hard_vocab_limit=hard_vocab_limit,
        minloglevel=2,
    )
    return Path(f"{model_prefix}.model")


class Tokenizer:
    def __init__(self, model_file: str | Path | None = None, model_proto: bytes | None = None):
        self.sp = spm.SentencePieceProcessor()
        if model_proto is not None:
            self.sp.LoadFromSerializedProto(model_proto)
        else:
            self.sp.Load(str(model_file))
        self.vocab = [self.sp.IdToPiece(i) for i in range(self.sp.GetPieceSize())]

    def __len__(self) -> int:
        return len(self.vocab)

    def encode(self, text: str | list[str], threads: int = 1):
        return self.sp.Encode(text, num_threads=threads)

    def pieces(self, text: str) -> list[str]:
        return self.sp.Encode(text, out_type=str)

    def decode(self, ids: list[int]) -> str:
        return self.sp.Decode(ids)

    def decode_pieces(self, pieces: list[str]) -> str:
        return self.sp.DecodePieces(pieces)

    def piece_id(self, piece: str) -> int:
        return self.sp.PieceToId(piece)

    def word_starts(self) -> list[bool]:
        """For each id: does the piece start a new word (SentencePiece's "▁" mark)?"""
        return [p.startswith("\u2581") for p in self.vocab]
