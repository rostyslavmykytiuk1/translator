"""Train the translation model (PLAN.md section 4.4).

    python -m lightmt.train --config configs/base.yaml configs/xx.yaml [--set train.run_name=...]

Output in runs/<run_name>/: train.log, metrics.jsonl, snapshots, last.pt (to resume: run the
same command again) and, at the end, final.pt: the better of the average of the last
snapshots and the best single snapshot, with everything export needs inside it.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf

from lightmt.config import (
    Config,
    TrainConfig,
    config_from_yaml,
    config_to_yaml,
    load_config,
    model_dims,
    updates_for_size,
)
from lightmt.data import BatchDataset, PreparedData, collate, example_sizes, make_batches
from lightmt.model import Transformer, build_model, count_parameters
from lightmt.text import tag
from lightmt.tokenizer import BOS_ID, EOS_ID, PAD_ID, Tokenizer

log = logging.getLogger("lightmt")


def get_logger(log_file: Path | None = None) -> logging.Logger:
    if not log.handlers:
        log.setLevel(logging.INFO)
        h = logging.StreamHandler(sys.stdout)
        h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        log.addHandler(h)
    for h in list(log.handlers):  # one file handler, for the current run
        if isinstance(h, logging.FileHandler):
            log.removeHandler(h)
            h.close()
    if log_file is not None:
        fh = logging.FileHandler(log_file)
        fh.setFormatter(log.handlers[0].formatter)
        log.addHandler(fh)
    return log


# Settings a resumed run takes from the command line or config; all others stay as saved.
RESUME_SETTINGS = ("max_tokens", "accum", "num_workers", "max_updates", "patience")


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def bf16_ok(device: str, precision: str) -> bool:
    """bf16 autocast only on GPUs that support it natively (RTX 30 / A-series and newer)."""
    return (device == "cuda" and precision == "bf16"
            and torch.cuda.is_bf16_supported(including_emulation=False))


def lr_at(update: int, peak: float, warmup: int) -> float:
    """Linear warm-up, then inverse-square-root decay."""
    update = max(update, 1)
    return peak * min(update / warmup, math.sqrt(warmup / update))


def run_info(data: PreparedData) -> dict:
    def git(*args):
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True,
                                  cwd=Path(__file__).parent, timeout=10).stdout.strip()
        except Exception:  # noqa: BLE001 - not a git checkout
            return ""
    import ctranslate2
    import sentencepiece

    return {"git_commit": git("rev-parse", "HEAD") or "unknown",
            "git_dirty": bool(git("status", "--porcelain")),
            "python": platform.python_version(), "torch": torch.__version__,
            "ctranslate2": ctranslate2.__version__, "sentencepiece": sentencepiece.__version__,
            "data": str(data.dir), "data_stats": data.stats}


class DevSet:
    """Development pairs, encoded once: teacher-forced loss and greedy chrF per direction."""

    def __init__(self, data_dir: Path, lang: str, tok: Tokenizer, n_translate: int):
        self.lang, self.tok = lang, tok
        self.text = {c: (data_dir / f"dev.{c}").read_text(encoding="utf-8").splitlines()
                     for c in ("en", lang)}
        self.ids = {c: tok.encode(self.text[c]) for c in self.text}
        self.n_translate = n_translate

    def directions(self):
        return [("en", self.lang), (self.lang, "en")]

    @torch.no_grad()
    def evaluate(self, model: Transformer, device: str, amp) -> dict:
        import sacrebleu

        model.eval()
        out = {}
        total_loss, total_tokens = 0.0, 0
        for src_lang, tgt_lang in self.directions():
            t_id = self.tok.piece_id(tag(tgt_lang))
            srcs = [[t_id] + s + [EOS_ID] for s in self.ids[src_lang]]
            tgts = self.ids[tgt_lang]
            for i in range(0, len(srcs), 64):
                src, tgt_in, tgt_out = (x.to(device) for x in collate(srcs[i:i + 64],
                                                                       tgts[i:i + 64]))
                with amp():
                    logits = model(src, tgt_in)
                total_loss += F.cross_entropy(logits.float().flatten(0, 1), tgt_out.flatten(),
                                              ignore_index=PAD_ID, reduction="sum").item()
                total_tokens += int((tgt_out != PAD_ID).sum())
            n = min(self.n_translate, len(srcs))
            order = sorted(range(n), key=lambda k: len(srcs[k]))
            decoded = {}
            for i in range(0, n, 100):
                idx = order[i:i + 100]
                batch = collate([srcs[k] for k in idx], [[] for _ in idx])[0].to(device)
                max_len = int(1.5 * batch.shape[1]) + 10
                with amp():
                    for k, ids in zip(idx, model.greedy(batch, BOS_ID, EOS_ID, max_len),
                                      strict=True):
                        decoded[k] = self.tok.decode(ids)
            hyps = [decoded[k] for k in range(n)]
            refs = self.text[tgt_lang][:n]
            chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
            out[f"chrf_{src_lang}_{tgt_lang}"] = chrf
        out["dev_loss"] = total_loss / max(total_tokens, 1)
        out["chrf"] = float(np.mean([out[f"chrf_{a}_{b}"] for a, b in self.directions()]))
        model.train()
        return out


def save_weights(model: Transformer, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save({k: v.detach().float().cpu() for k, v in model.state_dict().items()}, tmp)
    tmp.replace(path)


def average(paths: list[Path]) -> dict:
    avg = None
    for p in paths:
        sd = torch.load(p, map_location="cpu", weights_only=True)
        if avg is None:
            avg = {k: v.clone().double() for k, v in sd.items()}
        else:
            for k in avg:
                avg[k] += sd[k].double()
    return {k: (v / len(paths)).float() for k, v in avg.items()}


def main(argv: list[str] | None = None) -> Path:
    p = argparse.ArgumentParser(prog="python -m lightmt.train", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", nargs="+", default=["configs/base.yaml"])
    p.add_argument("--set", nargs="*", default=[], help="overrides such as train.accum=8")
    p.add_argument("--data", default=None, help="prepared data folder (default data.out_dir)")
    args = p.parse_args(argv)
    cfg = load_config(*args.config, overrides=args.set)
    return train(cfg, Path(args.data or cfg.data.out_dir))


def train(cfg: Config, data_dir: Path) -> Path:
    # batches change shape all the time: growable memory segments fragment less
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    tc = cfg.train
    run_dir = Path(tc.out_dir) / tc.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    get_logger(run_dir / "train.log")
    last = run_dir / "last.pt"
    state = None
    old_max_tokens = tc.max_tokens
    if last.exists():  # resume: the run's own config wins, except for RESUME_SETTINGS
        state = torch.load(last, map_location="cpu", weights_only=False)
        saved = config_from_yaml(state["config"])
        new = _flat(OmegaConf.to_container(OmegaConf.structured(cfg)))
        old = _flat(OmegaConf.to_container(OmegaConf.structured(saved)))
        old_max_tokens = saved.train.max_tokens
        default = TrainConfig()
        for key in RESUME_SETTINGS:  # given on resume (not the default): replaces the saved one
            if getattr(tc, key) != getattr(default, key):
                setattr(saved.train, key, getattr(tc, key))
        new.update({f"train.{k}": getattr(saved.train, k) for k in RESUME_SETTINGS})
        changed = [f"{k} {old[k]} -> {new[k]}" for k in sorted(new) if new[k] != old.get(k)]
        cfg, tc = saved, saved.train
        log.info("resuming from %s at update %d", last, state["state"]["update"])
        for c in changed:
            name = c.split()[0]
            if name.removeprefix("train.") in RESUME_SETTINGS:
                log.info("changed on resume: %s", c)
            else:
                log.warning("ignored on resume (the run keeps its own value; use a new "
                            "train.run_name to change it): %s", c)
    data = PreparedData(data_dir)
    if data.lang != cfg.lang:
        raise ValueError(f"the data in {data_dir} is for '{data.lang}', the config for "
                         f"'{cfg.lang}'")
    tok = Tokenizer(data_dir / "spm.model")
    size, dims = model_dims(cfg.model, data.stats["train_pairs"])
    max_updates = tc.max_updates or updates_for_size(size)
    torch.manual_seed(tc.seed)
    random.seed(tc.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(len(tok), dims, cfg.model.max_positions).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=tc.lr, betas=(0.9, 0.98), eps=1e-9,
                            weight_decay=tc.weight_decay)
    use_bf16 = bf16_ok(device, tc.precision)
    if device == "cuda" and tc.precision == "bf16" and not use_bf16:
        log.warning("this GPU has no native bf16, so training runs in fp32: slower, with more "
                    "memory; lower train.max_tokens and raise train.accum if memory runs out")

    def amp():
        return torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16)

    s = {"update": 0, "epoch": 0, "batch": 0, "best_chrf": -1.0, "since_best": 0,
         "snapshots": [], "done": False}
    if state is not None:
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        s = state["state"]
        torch.set_rng_state(state["rng"]["torch"])
        if device == "cuda" and state["rng"].get("cuda") is not None:
            torch.cuda.set_rng_state(state["rng"]["cuda"])
        if s["done"] and s["update"] < max_updates and s["since_best"] < tc.patience:
            s["done"] = False  # finished earlier, but max_updates was raised
        if s["update"] >= max_updates:
            s["done"] = True  # max_updates lowered to where the run is: just finish
    else:
        (run_dir / "config.yaml").write_text(config_to_yaml(cfg))
        (run_dir / "run_info.json").write_text(json.dumps(run_info(data), indent=2))
    log.info("model %s: %s, %.1f M parameters; %d training pairs, %d updates of about %d "
             "tokens; device %s%s", size, dims, count_parameters(model) / 1e6,
             data.stats["train_pairs"], max_updates, tc.max_tokens * tc.accum, device,
             " (bf16)" if use_bf16 else "")
    dev = DevSet(data_dir, cfg.lang, tok, tc.dev_sentences)
    sizes = example_sizes(data)
    metrics_file = open(run_dir / "metrics.jsonl", "a")

    def checkpoint():
        rng = {"torch": torch.get_rng_state(),
               "cuda": torch.cuda.get_rng_state() if device == "cuda" else None}
        tmp = run_dir / "last.tmp"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "state": s,
                    "rng": rng, "config": config_to_yaml(cfg)}, tmp)
        tmp.replace(last)

    model.train()
    started, window_tokens, window_loss, window_start = time.time(), 0, 0.0, time.time()
    while not s["done"]:
        batches = make_batches(sizes, tc.max_tokens, tc.seed, s["epoch"])
        if s["batch"] and "n_batches" not in s:  # a checkpoint from before n_batches was kept
            s["n_batches"] = len(make_batches(sizes, old_max_tokens, tc.seed, s["epoch"]))
        if s["batch"] and s["n_batches"] != len(batches):
            # max_tokens changed on resume: continue at the same share of the epoch
            s["batch"] = round(s["batch"] * len(batches) / s["n_batches"])
            log.info("batch size changed: continuing this epoch at batch %d of %d", s["batch"],
                     len(batches))
        s["n_batches"] = len(batches)
        dataset = BatchDataset(data, batches, sizes, data_dir / "spm.model", cfg.terms,
                               cfg.languages, tc.seed, s["epoch"])
        sampler = range(s["batch"], len(batches))
        # its own generator: creating a loader must not draw from the RNG that dropout uses,
        # or a resumed run would differ from an uninterrupted one
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, sampler=sampler,
                                             num_workers=tc.num_workers,
                                             pin_memory=device == "cuda",
                                             prefetch_factor=8 if tc.num_workers else None,
                                             generator=torch.Generator().manual_seed(tc.seed))
        micro, tokens, loss_sum = 0, 0, 0.0
        opt.zero_grad(set_to_none=True)  # an unfinished update at the end of an epoch is dropped
        for b, (src, tgt_in, tgt_out) in zip(sampler, loader, strict=False):
            n_tok = int((tgt_out != PAD_ID).sum())  # counted on the CPU: no GPU sync
            src, tgt_in, tgt_out = (x.to(device, non_blocking=True) for x in (src, tgt_in, tgt_out))
            with amp():
                logits = model(src, tgt_in)
            loss = F.cross_entropy(logits.float().flatten(0, 1), tgt_out.flatten(),
                                   ignore_index=PAD_ID, label_smoothing=tc.label_smoothing,
                                   reduction="sum")
            loss.backward()
            tokens += n_tok
            loss_sum += loss.detach()
            micro += 1
            if micro < tc.accum:
                continue
            # one update: gradients averaged over every target token of its batches
            for prm in model.parameters():
                if prm.grad is not None:
                    prm.grad.div_(tokens)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            lr = lr_at(s["update"] + 1, tc.lr, tc.warmup)
            for group in opt.param_groups:
                group["lr"] = lr
            opt.step()
            opt.zero_grad(set_to_none=True)
            s["update"] += 1
            s["batch"] = b + 1
            window_tokens += tokens
            window_loss += float(loss_sum)
            micro, tokens, loss_sum = 0, 0, 0.0
            u = s["update"]
            if u % tc.log_every == 0:
                elapsed = time.time() - window_start
                log.info("update %d loss %.3f lr %.2e grad %.2f %.0f tok/s epoch %d", u,
                         window_loss / max(window_tokens, 1), lr, float(grad_norm),
                         window_tokens / max(elapsed, 1e-9), s["epoch"])
                window_tokens, window_loss, window_start = 0, 0.0, time.time()
            if u % tc.eval_every == 0 or u >= max_updates:
                m = dev.evaluate(model, device, amp)
                snap = run_dir / f"snap_{u:07d}.pt"
                save_weights(model, snap)
                s["snapshots"].append(snap.name)
                for old in s["snapshots"][:-tc.keep_last]:
                    (run_dir / old).unlink(missing_ok=True)
                s["snapshots"] = s["snapshots"][-tc.keep_last:]
                if m["chrf"] > s["best_chrf"]:
                    s["best_chrf"], s["since_best"] = m["chrf"], 0
                    save_weights(model, run_dir / "best.pt")
                else:
                    s["since_best"] += 1
                m.update(update=u, hours=round((time.time() - started) / 3600, 3))
                metrics_file.write(json.dumps(m) + "\n")
                metrics_file.flush()
                log.info("eval at %d: dev loss %.3f, chrF %s (best %.2f)", u, m["dev_loss"],
                         ", ".join(f"{k[5:]} {v:.2f}" for k, v in m.items()
                                   if k.startswith("chrf_")), s["best_chrf"])
                if s["since_best"] >= tc.patience:
                    log.info("no better dev chrF for %d evaluations: stopping", tc.patience)
                    s["done"] = True
                if u >= max_updates:
                    s["done"] = True
                checkpoint()
                if s["done"]:
                    break
        else:  # the epoch ended without stopping
            s["epoch"] += 1
            s["batch"] = 0
    metrics_file.close()
    return finish(model, cfg, s, run_dir, data_dir, tok, dev, dims, size, device, amp)


def finish(model, cfg, s, run_dir, data_dir, tok, dev, dims, size, device, amp) -> Path:
    """final.pt: the better (on dev chrF) of the snapshot average and the best snapshot."""
    snaps = [run_dir / n for n in s["snapshots"] if (run_dir / n).exists()]
    candidates = {"best": torch.load(run_dir / "best.pt", map_location="cpu", weights_only=True)}
    if len(snaps) > 1:
        candidates[f"average of last {len(snaps)}"] = average(snaps)
    scores = {}
    for name, weights in candidates.items():
        model.load_state_dict(weights)
        scores[name] = dev.evaluate(model, device, amp)["chrf"]
        log.info("final candidate %s: dev chrF %.2f", name, scores[name])
    chosen = max(scores, key=scores.get)
    final = run_dir / "final.pt"
    tmp = final.with_suffix(".tmp")
    torch.save({"model": candidates[chosen], "dims": dims, "size": size,
                "max_positions": cfg.model.max_positions, "lang": cfg.lang,
                "languages": {c: vars(cfg.languages[c]) for c in ("en", cfg.lang)},
                "spm": (data_dir / "spm.model").read_bytes(), "config": config_to_yaml(cfg),
                "update": s["update"], "chosen": chosen, "dev_chrf": scores[chosen],
                "run_info": json.loads((run_dir / "run_info.json").read_text())}, tmp)
    tmp.replace(final)
    log.info("wrote %s (%s, dev chrF %.2f)", final, chosen, scores[chosen])
    return final


if __name__ == "__main__":
    main()
