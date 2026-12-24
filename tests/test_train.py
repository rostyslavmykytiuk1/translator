import json
from pathlib import Path

import numpy as np
import pytest
import torch

from conftest import toy_config, toy_pairs, write_corpus
from lightmt import train as train_mod
from lightmt.data import BatchDataset, PreparedData, TermSampler, example_sizes, make_batches
from lightmt.export import load_final
from lightmt.prepare import prepare
from lightmt.text import TERM, tag
from lightmt.tokenizer import BOS_ID, EOS_ID, Tokenizer


def test_learning_rate_schedule():
    assert train_mod.lr_at(1, 1.0, 100) == pytest.approx(0.01)
    assert train_mod.lr_at(100, 1.0, 100) == pytest.approx(1.0)
    assert train_mod.lr_at(400, 1.0, 100) == pytest.approx(0.5)


def test_bf16_only_where_the_gpu_supports_it(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_bf16_supported",
                        lambda including_emulation=True: including_emulation)
    assert not train_mod.bf16_ok("cuda", "bf16")  # only emulated: fp32
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda including_emulation=True: True)
    assert train_mod.bf16_ok("cuda", "bf16")
    assert not train_mod.bf16_ok("cpu", "bf16") and not train_mod.bf16_ok("cuda", "fp32")


def test_batches_cover_every_example_within_the_token_limit():
    rng = np.random.default_rng(0)
    sizes = rng.integers(3, 60, 5000).astype(np.int32)
    batches = make_batches(sizes, 600, seed=1, epoch=0)
    seen = np.concatenate(batches)
    assert sorted(seen.tolist()) == list(range(5000))
    assert all(len(b) * sizes[b].max() <= 600 for b in batches)
    again = make_batches(sizes, 600, seed=1, epoch=0)
    assert all((a == b).all() for a, b in zip(batches, again, strict=True))
    other = make_batches(sizes, 600, seed=1, epoch=1)
    assert any(len(a) != len(b) or (a != b).any() for a, b in zip(batches, other, strict=False))


@pytest.fixture(scope="module")
def toy_data(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("toydata")
    en, zh = write_corpus(tmp / "raw", toy_pairs(300, seed=11))
    cfg = toy_config(tmp, en, zh)
    prepare(cfg)
    return cfg, Path(cfg.data.out_dir)


def test_batches_hold_both_directions_tags_and_terms(toy_data):
    cfg, data_dir = toy_data
    data = PreparedData(data_dir)
    tok = Tokenizer(data_dir / "spm.model")
    sizes = example_sizes(data)
    batches = make_batches(sizes, 400, cfg.train.seed, 0)
    cfg.terms.fraction = 1.0
    ds = BatchDataset(data, batches, sizes, data_dir / "spm.model", cfg.terms, cfg.languages,
                      cfg.train.seed, 0)
    tags = {tok.piece_id(tag("en")), tok.piece_id(tag("zh"))}
    seen_tags, with_terms = set(), 0
    for b in range(len(ds)):
        src, tgt_in, tgt_out = ds[b]
        assert (tgt_in[:, 0] == BOS_ID).all()
        planned = int(sizes[batches[b]].max())  # terms never make a batch exceed its plan
        assert src.shape[1] <= planned and tgt_out.shape[1] <= planned
        assert src.numel() <= 400 and tgt_out.numel() <= 400
        for row_src, row_out in zip(src.tolist(), tgt_out.tolist(), strict=True):
            seen_tags.add(row_src[0])
            assert row_src[0] in tags and EOS_ID in row_src and EOS_ID in row_out
            if tok.piece_id(TERM) in row_src:
                with_terms += 1
    assert seen_tags == tags and with_terms > 0
    assert torch.equal(ds[3][0], ds[3][0])  # the same batch every time


def test_terms_come_from_the_target(toy_data):
    cfg, data_dir = toy_data
    tok = Tokenizer(data_dir / "spm.model")
    sampler = TermSampler(tok, cfg.terms, cfg.languages)
    rng = np.random.default_rng(0)
    zh = "猫看大狗吃鱼。"
    en = "The small cat sees a big dog."
    for _ in range(50):
        for term in sampler.sample(tok.encode(zh), "zh", rng):
            assert tok.decode(term) in zh
        for term in sampler.sample(tok.encode(en), "en", rng):
            words = tok.decode(term).split()
            assert all(any(w.startswith(t) for w in en.split()) for t in words)


def test_a_tiny_model_learns_its_training_pairs(tmp_path):
    pairs = toy_pairs(240, seed=12, max_words=4)
    en, zh = write_corpus(tmp_path / "raw", pairs)
    cfg = toy_config(tmp_path, en, zh, **{
        "model.d_model": 128, "model.ff": 256, "model.enc_layers": 2, "model.dec_layers": 2,
        "train.max_updates": 600, "train.eval_every": 300, "terms.fraction": 0.0,
        "data.placeholder_fraction": 0.0})
    prepare(cfg)
    final = train_mod.train(cfg, Path(cfg.data.out_dir))
    model, ckpt, tok = load_final(final)
    data = PreparedData(cfg.data.out_dir)
    rows = data.rows[:200]
    src = [[tok.piece_id(tag("zh"))] + data.sentence("en", int(r)) + [EOS_ID] for r in rows]
    width = max(map(len, src))
    batch = torch.tensor([s + [0] * (width - len(s)) for s in src])
    out = model.greedy(batch, BOS_ID, EOS_ID, 20)
    correct = sum(o == data.sentence("zh", int(r)) for o, r in zip(out, rows, strict=True))
    assert correct >= 180, correct  # at least 90% exactly right


def test_resume_gives_the_same_weights(tmp_path, monkeypatch):
    # bit-for-bit equality holds on the CPU; GPU kernels may add in a different order
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(200, seed=13))
    common = {"train.eval_every": 3, "model.dropout": 0.1, "terms.fraction": 0.5}
    straight = toy_config(tmp_path / "a", en, zh, **common, **{"train.max_updates": 6})
    prepare(straight)
    train_mod.train(straight, Path(straight.data.out_dir))
    halves = toy_config(tmp_path / "b", en, zh, **common, **{"train.max_updates": 3})
    prepare(halves)
    train_mod.train(halves, Path(halves.data.out_dir))
    halves.train.max_updates = 6
    train_mod.train(halves, Path(halves.data.out_dir))  # resumes from last.pt
    a = torch.load(tmp_path / "a/runs/toy/last.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "b/runs/toy/last.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    lines = (tmp_path / "b/runs/toy/metrics.jsonl").read_text().splitlines()
    assert [json.loads(x)["update"] for x in lines] == [3, 6]


def test_resume_takes_new_batch_settings(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(200, seed=14))
    cfg = toy_config(tmp_path, en, zh, **{"train.eval_every": 3, "train.max_updates": 3})
    prepare(cfg)
    train_mod.train(cfg, Path(cfg.data.out_dir))
    cfg.train.max_updates, cfg.train.max_tokens, cfg.train.accum = 6, 400, 2
    cfg.train.lr = 0.01  # not a resume setting: ignored, with a warning
    with caplog.at_level(logging.INFO, logger="lightmt"):
        train_mod.train(cfg, Path(cfg.data.out_dir))
    log = caplog.text
    assert "changed on resume: train.max_tokens 800 -> 400" in log
    assert "ignored on resume" in log and "train.lr" in log
    state = torch.load(tmp_path / "runs/toy/last.pt", weights_only=False)
    assert state["state"]["update"] == 6


def test_resume_from_an_older_checkpoint_rescales_the_epoch(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(200, seed=15))
    cfg = toy_config(tmp_path, en, zh, **{"train.eval_every": 3, "train.max_updates": 3})
    prepare(cfg)
    train_mod.train(cfg, Path(cfg.data.out_dir))
    last = tmp_path / "runs/toy/last.pt"
    state = torch.load(last, weights_only=False)
    del state["state"]["n_batches"]  # as written by the first version of the code
    torch.save(state, last)
    cfg.train.max_updates, cfg.train.max_tokens = 5, 400
    with caplog.at_level(logging.INFO, logger="lightmt"):
        train_mod.train(cfg, Path(cfg.data.out_dir))
    assert "continuing this epoch at batch" in caplog.text


def test_resume_without_a_setting_keeps_the_runs_value(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(200, seed=16))
    cfg = toy_config(tmp_path, en, zh, **{"train.eval_every": 3, "train.max_updates": 3,
                                          "train.max_tokens": 700})
    prepare(cfg)
    train_mod.train(cfg, Path(cfg.data.out_dir))
    cfg.train.max_tokens = 6250  # the default: as if not given on the resume command
    train_mod.train(cfg, Path(cfg.data.out_dir))
    saved = torch.load(tmp_path / "runs/toy/last.pt", weights_only=False)["config"]
    assert "max_tokens: 700" in saved


def test_resume_with_a_lower_max_updates_just_finishes(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(200, seed=17))
    cfg = toy_config(tmp_path, en, zh, **{"train.eval_every": 3, "train.max_updates": 9})
    prepare(cfg)
    run = tmp_path / "runs/toy"
    train_mod.train(cfg, Path(cfg.data.out_dir))
    (run / "final.pt").unlink()
    state = torch.load(run / "last.pt", weights_only=False)
    state["state"].update(update=6, done=False)  # as if stopped at update 6 of 9
    torch.save(state, run / "last.pt")
    cfg.train.max_updates = 6
    train_mod.train(cfg, Path(cfg.data.out_dir))
    assert torch.load(run / "last.pt", weights_only=False)["state"]["update"] == 6
    assert (run / "final.pt").exists()
