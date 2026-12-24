"""Translate FLORES devtest with the public OPUS-MT English-Chinese models: the yardstick of
the English-Chinese test (PLAN.md section 6). Only for the rented test machine, with
internet; the models are never shipped and never used to make training data.

    uv run --with transformers --with sacremoses python scripts/yardstick_opus_mt.py \\
        data/raw/flores/devtest.en data/raw/flores/devtest.zh evals/opus-mt
"""

import sys
from pathlib import Path

import torch
from transformers import MarianMTModel, MarianTokenizer


def translate(name: str, lines: list[str], prefix: str = "") -> list[str]:
    tok = MarianTokenizer.from_pretrained(name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = MarianMTModel.from_pretrained(name).to(device).eval()
    out = []
    for i in range(0, len(lines), 32):
        batch = tok([prefix + line for line in lines[i:i + 32]], return_tensors="pt",
                    padding=True, truncation=True).to(device)
        with torch.no_grad():
            generated = model.generate(**batch, num_beams=4, max_new_tokens=256)
        out += tok.batch_decode(generated, skip_special_tokens=True)
    return out


def main() -> None:
    english, chinese, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    en = Path(english).read_text(encoding="utf-8").rstrip("\n").split("\n")
    zh = Path(chinese).read_text(encoding="utf-8").rstrip("\n").split("\n")
    # opus-mt-en-zh writes several Chinese variants: the first token picks Simplified Mandarin
    hyp_zh = translate("Helsinki-NLP/opus-mt-en-zh", en, prefix=">>cmn_Hans<< ")
    hyp_en = translate("Helsinki-NLP/opus-mt-zh-en", zh)
    (out / "hyp.zh").write_text("\n".join(hyp_zh) + "\n", encoding="utf-8")
    (out / "hyp.en").write_text("\n".join(hyp_en) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
