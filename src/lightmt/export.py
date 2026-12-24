"""Export a trained model for fast CPU translation with CTranslate2 (PLAN.md section 4.5,
appendix A).

    python -m lightmt.export --checkpoint runs/<run>/final.pt --out exported/enxx

The folder holds the CTranslate2 model (8-bit weights by default), the tokenizer
(sentencepiece.model) and settings.json (languages, tags, text rules). After writing it, the
export is checked against PyTorch on a few sentences: identical greedy tokens with float32
weights, and the 8-bit copy is translated once to prove it loads.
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
from lightmt.tokenizer import BOS_ID, EOS_ID, Tokenizer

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
            "quantization": quantization, "size": ckpt["size"], "dims": ckpt["dims"],
            "update": ckpt["update"], "dev_chrf": ckpt["dev_chrf"],
            "git_commit": ckpt["run_info"].get("git_commit", "unknown")}


def check(model: Transformer, tok: Tokenizer, ct2_dir: Path, sentences: list[list[str]],
          compare: bool) -> dict:
    """Translate `sentences` (source pieces, tag first) with CTranslate2 and, when `compare`,
    with PyTorch greedy decoding: returns how many token sequences differ."""
    import ctranslate2

    translator = ctranslate2.Translator(str(ct2_dir), device="cpu", intra_threads=4)
    res = translator.translate_batch(sentences, beam_size=1, max_decoding_length=64)
    ct2 = [r.hypotheses[0] for r in res]
    if not compare:
        return {"translated": len(ct2)}
    src = [[tok.piece_id(p) for p in s] + [EOS_ID] for s in sentences]
    width = max(len(s) for s in src)
    batch = torch.tensor([s + [0] * (width - len(s)) for s in src])
    ours = [[tok.vocab[i] for i in ids] for ids in model.greedy(batch, BOS_ID, EOS_ID, 64)]
    ours = [o[:64] for o in ours]
    differ = sum(1 for a, b in zip(ours, ct2, strict=True) if a != b)
    return {"translated": len(ct2), "differ": differ}


def export(checkpoint: str | Path, out_dir: str | Path, quantization: str = "int8",
           check_sentences: list[str] | None = None) -> dict:
    out = Path(out_dir)
    model, ckpt, tok = load_final(checkpoint)
    heads = ckpt["dims"]["heads"]
    lang = ckpt["lang"]
    texts = check_sentences or ["This is a short test sentence.", "Hello, world!"]
    pieces = []
    for i, t in enumerate(texts):
        to = lang if i % 2 == 0 else "en"
        pieces.append([tag(to)] + tok.pieces(t))
    with tempfile.TemporaryDirectory() as tmp:  # float32 copy, only for the check
        f32 = Path(tmp) / "f32"
        write_ct2(model, tok.vocab, heads, f32, "float32")
        result = {"float32": check(model, tok, f32, pieces, compare=True)}
    if out.exists():
        shutil.rmtree(out)
    write_ct2(model, tok.vocab, heads, out, quantization)
    (out / "sentencepiece.model").write_bytes(ckpt["spm"])
    (out / "settings.json").write_text(json.dumps(settings(ckpt, quantization), indent=2,
                                                  ensure_ascii=False))
    result[quantization] = check(model, tok, out, pieces, compare=False)
    if result["float32"]["differ"]:
        raise RuntimeError(f"the float32 export translates differently from PyTorch: {result}")
    return result


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m lightmt.export", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", required=True, help="runs/<run>/final.pt")
    p.add_argument("--out", required=True, help="output folder, e.g. exported/enxx")
    p.add_argument("--quantization", default="int8",
                   help="int8 (default, smallest and fastest on CPU) or float32")
    args = p.parse_args(argv)
    result = export(args.checkpoint, args.out, args.quantization)
    print(f"exported to {args.out}: {result}")


if __name__ == "__main__":
    main()
