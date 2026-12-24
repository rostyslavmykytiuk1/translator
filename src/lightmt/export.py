"""Export a trained model for fast CPU translation with CTranslate2 (PLAN.md section 4.5,
appendix A).

    python -m lightmt.export --checkpoint runs/<run>/final.pt --out exported/enxx

The folder holds the CTranslate2 model (8-bit weights by default), the tokenizer
(sentencepiece.model) and settings.json (languages, tags, text rules). Before writing it, a
float32 copy must translate two fixed sentences exactly as PyTorch does (greedy decoding);
--check-english / --check-other count differences on whole sentence files as well. The 8-bit
copy is translated once to prove it loads.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch

from lightmt.model import LN_EPS, Transformer, build_model, sinusoids
from lightmt.text import BOS, EOS, PAD, PLACEHOLDERS, TERM, UNK, tag
from lightmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer

SETTINGS_FORMAT = 1


def load_final(path: str | Path):
    """final.pt -> (model in eval mode, checkpoint dict, tokenizer)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    tok = Tokenizer(model_proto=ckpt["spm"])
    model = build_model(len(tok), ckpt["dims"], ckpt["max_positions"])
    model.load_state_dict(ckpt["model"])
    return model.eval(), ckpt, tok


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy()


def build_spec(model: Transformer, vocab: list[str], heads: int):
    import ctranslate2
    from ctranslate2.specs import common_spec, transformer_spec

    spec = transformer_spec.TransformerSpec.from_config(
        (len(model.encoder), len(model.decoder)), heads, pre_norm=True,
        activation=common_spec.Activation.RELU)
    spec.config.layer_norm_epsilon = LN_EPS
    spec.config.unk_token, spec.config.bos_token, spec.config.eos_token = UNK, BOS, EOS
    spec.config.decoder_start_token = BOS
    spec.config.add_source_eos = True  # training sources end with </s>
    emb = _np(model.embed.weight)
    pos = _np(sinusoids(model.positions.shape[0], model.d_model))

    def linear(s, m):
        s.weight, s.bias = _np(m.weight), _np(m.bias)

    def norm(s, m):
        s.gamma, s.beta = _np(m.weight), _np(m.bias)

    def attention(s, m):
        norm(s.layer_norm, m.norm)
        if m.cross:
            linear(s.linear[0], m.q)
            linear(s.linear[1], m.kv)
        else:
            linear(s.linear[0], m.qkv)
        linear(s.linear[-1], m.out)

    def ffn(s, m):
        norm(s.layer_norm, m.norm)
        linear(s.linear_0, m.linear_0)
        linear(s.linear_1, m.linear_1)

    enc, dec = spec.encoder, spec.decoder
    enc.embeddings[0].weight = emb
    enc.scale_embeddings = True
    enc.position_encodings.encodings = pos
    for s, layer in zip(enc.layer, model.encoder, strict=True):
        attention(s.self_attention, layer.self_attn)
        ffn(s.ffn, layer.ffn)
    norm(enc.layer_norm, model.enc_norm)
    dec.embeddings.weight = emb  # the same array three times: stored once
    dec.scale_embeddings = True
    dec.position_encodings.encodings = pos
    for s, layer in zip(dec.layer, model.decoder, strict=True):
        attention(s.self_attention, layer.self_attn)
        attention(s.attention, layer.cross_attn)
        ffn(s.ffn, layer.ffn)
    norm(dec.layer_norm, model.dec_norm)
    dec.projection.weight = emb
    spec.register_source_vocabulary(vocab)
    spec.register_target_vocabulary(vocab)
    del ctranslate2
    return spec


def write_ct2(model: Transformer, vocab: list[str], heads: int, out_dir: Path,
              quantization: str) -> None:
    from ctranslate2.converters.converter import Converter

    spec = build_spec(model, vocab, heads)

    class _Converter(Converter):
        def _load(self):
            return spec

    _Converter().convert(str(out_dir), quantization=quantization, force=True)


def settings(ckpt: dict, quantization: str) -> dict:
    lang = ckpt["lang"]
    return {"format": SETTINGS_FORMAT, "lang": lang, "languages": ckpt["languages"],
            "tags": {c: tag(c) for c in ("en", lang)}, "term": TERM,
            "placeholders": PLACEHOLDERS, "pad": PAD, "max_sentence_tokens": 200,
            "max_positions": ckpt["max_positions"],
            "length_ratio": ckpt["run_info"]["data_stats"].get("median_length_ratio", 1.0),
            "quantization": quantization, "size": ckpt["size"], "dims": ckpt["dims"],
            "update": ckpt["update"], "dev_chrf": ckpt["dev_chrf"],
            "git_commit": ckpt["run_info"].get("git_commit", "unknown")}


def check(model: Transformer, tok: Tokenizer, ct2_dir: Path, sentences: list[list[str]],
          compare: bool, threads: int = 4) -> dict:
    """Translate `sentences` (source pieces, tag first) greedily with CTranslate2 and, when
    `compare`, check every token against PyTorch (float32, CPU): fed the same source and the
    same prefix, PyTorch must pick the same next token at every position, end included.
    That is exactly the condition for PyTorch's own greedy translation to be identical, and
    it takes one forward pass instead of one per token. Returns how many sentences differ."""
    import ctranslate2

    translator = ctranslate2.Translator(str(ct2_dir), device="cpu", intra_threads=threads)
    positions = model.positions.shape[0]
    order = sorted(range(len(sentences)), key=lambda i: len(sentences[i]))
    differ, examples = 0, []
    for start in range(0, len(order), 64):
        idx = order[start:start + 64]
        limit = min(int(1.5 * max(len(sentences[i]) for i in idx)) + 10, positions - 1)
        res = translator.translate_batch([sentences[i] for i in idx], beam_size=1,
                                         max_decoding_length=limit, min_decoding_length=0)
        if not compare:
            continue
        hyps = [[tok.piece_id(p) for p in r.hypotheses[0]] for r in res]
        # CTranslate2 stopped either on </s> (then PyTorch must choose </s> there too) or at
        # the length limit
        wanted = [h + [EOS_ID] if len(h) < limit else h for h in hyps]
        srcs = [[tok.piece_id(p) for p in sentences[i]] + [EOS_ID] for i in idx]
        src_w, tgt_w = max(map(len, srcs)), max(map(len, wanted))
        src = torch.tensor([x + [PAD_ID] * (src_w - len(x)) for x in srcs])
        tgt_in = torch.tensor([[BOS_ID] + w[:-1] + [PAD_ID] * (tgt_w - len(w)) for w in wanted])
        with torch.no_grad():  # 16 rows at a time: full logits are rows x length x vocab
            best = torch.cat([model(src[r:r + 16], tgt_in[r:r + 16]).argmax(-1)
                              for r in range(0, len(idx), 16)])
        for k, (i, w) in enumerate(zip(idx, wanted, strict=True)):
            if best[k, : len(w)].tolist() != w:
                differ += 1
                if len(examples) < 3:
                    examples.append(tok.decode_pieces(sentences[i][1:]))
    out = {"translated": len(sentences)}
    if compare:
        out.update(differ=differ, examples=examples)
    return out


def _check_pieces(tok: Tokenizer, lang: str, english: list[str], other: list[str]):
    return ([[tag(lang)] + tok.pieces(t) for t in english]
            + [[tag("en")] + tok.pieces(t) for t in other])


def export(checkpoint: str | Path, out_dir: str | Path, quantization: str = "int8",
           check_english: list[str] | None = None, check_other: list[str] | None = None,
           float32_copy: str | Path | None = None, threads: int = 4) -> dict:
    """Export, then check: two fixed sentences must translate identically with float32
    weights (otherwise nothing is written), and optionally whole sentence lists, which are
    counted and reported."""
    out = Path(out_dir).resolve()
    if float32_copy:
        f32_out = Path(float32_copy).resolve()
        if f32_out == out or out in f32_out.parents or f32_out in out.parents:
            raise ValueError("--float32-copy must be a folder outside --out")
        if f32_out.exists() and not f32_out.is_dir():
            raise ValueError(f"{f32_out} exists and is not a folder")
    model, ckpt, tok = load_final(checkpoint)
    heads = ckpt["dims"]["heads"]
    lang = ckpt["lang"]
    fixed = _check_pieces(tok, lang, ["This is a short test sentence."], ["Hello, world!"])
    with tempfile.TemporaryDirectory() as tmp:  # float32 copy, for the checks
        f32 = Path(tmp) / "f32"
        write_ct2(model, tok.vocab, heads, f32, "float32")
        result = {"float32": check(model, tok, f32, fixed, compare=True)}
        if result["float32"]["differ"]:  # refuse before touching an earlier export
            raise RuntimeError(f"the float32 export translates differently from PyTorch: "
                               f"{result}; nothing was written to {out}")
        if check_english or check_other:
            result["float32_sentences"] = check(
                model, tok, f32, _check_pieces(tok, lang, check_english or [],
                                               check_other or []), compare=True, threads=threads)
        if float32_copy:  # kept only once the checks have passed
            (f32 / "sentencepiece.model").write_bytes(ckpt["spm"])
            (f32 / "settings.json").write_text(json.dumps(settings(ckpt, "float32"), indent=2,
                                                          ensure_ascii=False))
            if Path(float32_copy).exists():
                shutil.rmtree(float32_copy)
            shutil.move(str(f32), str(float32_copy))
    if out.exists():
        shutil.rmtree(out)
    write_ct2(model, tok.vocab, heads, out, quantization)
    (out / "sentencepiece.model").write_bytes(ckpt["spm"])
    (out / "settings.json").write_text(json.dumps(settings(ckpt, quantization), indent=2,
                                                  ensure_ascii=False))
    result[quantization] = check(model, tok, out, fixed, compare=False)
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m lightmt.export", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="runs/<run>/final.pt")
    p.add_argument("--out", required=True, help="output folder, e.g. exported/enxx")
    p.add_argument("--quantization", default="int8",
                   help="int8 (default, smallest and fastest on CPU) or float32")
    p.add_argument("--check-english", help="also check these English sentences (one per line)")
    p.add_argument("--check-other", help="also check these sentences in the other language")
    p.add_argument("--float32-copy", help="also keep the float32 export in this folder")
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args(argv)

    def lines(path):
        return Path(path).read_text(encoding="utf-8-sig").splitlines() if path else None

    result = export(args.checkpoint, args.out, args.quantization, lines(args.check_english),
                    lines(args.check_other), args.float32_copy, args.threads)
    print(f"exported to {args.out}: {result}")


if __name__ == "__main__":
    main()
