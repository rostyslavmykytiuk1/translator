"""Measure training speed and GPU memory for a model size and batch setting, with random
data, before a long run:

    python -m lightmt.tools.benchmark --size large --max-tokens 6250 --accum 4

Prints batches per second, target tokens per second, peak GPU memory and the hours that
train.max_updates updates would take. If it runs out of memory, lower --max-tokens and
raise --accum by the same factor (max_tokens x accum stays about 25,000).
"""

from __future__ import annotations

import argparse
import time

import torch
import torch.nn.functional as F

from lightmt.config import SIZES, updates_for_size
from lightmt.model import build_model, count_parameters
from lightmt.train import bf16_ok


def main(argv: list[str] | None = None) -> dict:
    p = argparse.ArgumentParser(prog="python -m lightmt.tools.benchmark", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--size", default="large", choices=sorted(SIZES))
    p.add_argument("--vocab", type=int, default=32000)
    p.add_argument("--max-tokens", type=int, default=6250)
    p.add_argument("--accum", type=int, default=4)
    p.add_argument("--length", type=int, default=40, help="sentence length in tokens")
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    args = p.parse_args(argv)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(args.vocab, SIZES[args.size]).to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, betas=(0.9, 0.98))
    use_bf16 = bf16_ok(device, args.precision)
    n = max(1, args.max_tokens // args.length)
    src = torch.randint(4, args.vocab, (n, args.length), device=device)
    tgt = torch.randint(4, args.vocab, (n, args.length), device=device)

    def update():
        for _ in range(args.accum):
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                logits = model(src, tgt)
            F.cross_entropy(logits.float().flatten(0, 1), tgt.flatten(), reduction="sum",
                            label_smoothing=0.1).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(3):  # warm-up
        update()
    if device == "cuda":
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    start = time.time()
    for _ in range(args.updates):
        update()
    if device == "cuda":
        torch.cuda.synchronize()
    seconds = (time.time() - start) / args.updates
    tokens = n * args.length * args.accum
    full = updates_for_size(args.size)
    result = {"size": args.size, "parameters_m": round(count_parameters(model) / 1e6, 1),
              "device": torch.cuda.get_device_name() if device == "cuda" else "cpu",
              "bf16": use_bf16, "sentences_per_batch": n, "tokens_per_update": tokens,
              "seconds_per_update": round(seconds, 3),
              "target_tokens_per_s": round(tokens / seconds),
              "peak_gpu_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
              if device == "cuda" else None,
              f"hours_for_{full}_updates": round(seconds * full / 3600, 1)}
    for k, v in result.items():
        print(f"{k}: {v}")
    return result


if __name__ == "__main__":
    main()
