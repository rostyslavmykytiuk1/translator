import json

import numpy as np
import pytest

from conftest import toy_config, toy_pairs, write_corpus
from lightmt.prepare import PrepareError, add_placeholders, first_occurrences, prepare
from lightmt.tokenizer import Tokenizer, special_symbols


def test_report_counts_every_step(tmp_path):
    pairs = toy_pairs(300, seed=2)
    bench = pairs[5]  # a benchmark sentence that also appears in the training data
    noisy = pairs + [
        ("", "猫。"),                                  # empty side
        ("Same text.", "Same text."),                 # identical sides
        ("Cat sees dog.", "Cat sees dog in English."),  # other side not Chinese
        (pairs[0][0].upper(), pairs[0][1]),           # duplicate after normalization
        ("Use <term> here.", "用<term>。"),           # special token in the text
        ("Cat " * 80 + ".", "猫" * 80 + "。"),        # too long
        ("Cat.", "猫狗鸟鱼树房河石云雨日月星书门窗红蓝绿小大老新。"),  # ratio far off
    ]
    en, zh = write_corpus(tmp_path / "raw", noisy)
    bench_file = tmp_path / "bench.en"
    bench_file.write_text(bench[0] + "\n")
    cfg = toy_config(tmp_path, en, zh, **{"data.exclude": f"[{bench_file}]"})
    stats = prepare(cfg)
    c = stats["counts"]
    assert c["read"] == len(noisy)
    assert c["dropped: empty side"] == 1
    assert c["dropped: both sides identical"] == 1
    assert c["dropped: zh side fails the script check"] == 1
    assert c["dropped: duplicate"] == 1
    assert c["dropped: contains a special token"] == 1
    assert c["dropped: longer than 64 tokens"] == 1
    assert c["dropped: length ratio far from the median"] == 1
    # the benchmark sentence, unless it was picked for dev/test itself
    assert c["dropped: repeats a development, test or benchmark sentence"] in (0, 1)
    out = tmp_path / "data"
    dev = (out / "dev.en").read_text().splitlines()
    test = (out / "test.en").read_text().splitlines()
    assert len(dev) == 20 and len(test) == 20 and not set(dev) & set(test)
    assert stats["train_pairs"] == len(np.load(out / "train.rows.npy"))
    assert not (out / "work").exists()  # temporary files removed
    assert json.loads((out / "stats.json").read_text())["lang"] == "zh"
    # nothing held out is trained on
    tok = Tokenizer(out / "spm.model")
    offsets = np.load(out / "train.en.off.npy")
    ids = np.fromfile(out / "train.en.bin", dtype=np.uint16)
    trained = {tok.decode(ids[offsets[i]:offsets[i + 1]].tolist())
               for i in np.load(out / "train.rows.npy")}
    assert not trained & (set(dev) | set(test) | {bench[0]})


def test_corpus_weight_repeats_pairs(tmp_path):
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(100, seed=3))
    en2, zh2 = write_corpus(tmp_path / "raw", toy_pairs(100, seed=4)[50:], name="second")
    cfg = toy_config(tmp_path, en, zh, **{
        "data.corpora": f"[{{english: {en}, other: {zh}}}, "
                        f"{{english: {en2}, other: {zh2}, weight: 3}}]"})
    stats = prepare(cfg)
    assert stats["train_rows"] > stats["train_pairs"]


def test_files_of_different_length_are_refused(tmp_path):
    en, zh = write_corpus(tmp_path / "raw", toy_pairs(100))
    zh.write_text("".join(zh.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(PrepareError, match="different numbers of lines"):
        prepare(toy_config(tmp_path, en, zh))


def test_stray_carriage_return_does_not_shift_lines(tmp_path):
    pairs = toy_pairs(100, seed=5)
    en, zh = write_corpus(tmp_path / "raw", pairs)
    en.write_text(en.read_text().replace(pairs[3][0], pairs[3][0][:4] + "\r" + pairs[3][0][4:]))
    stats = prepare(toy_config(tmp_path, en, zh))
    assert stats["counts"]["read"] == 100


def test_tsv_input(tmp_path):
    tsv = tmp_path / "pairs.tsv"
    tsv.write_text("".join(f"{a}\t{b}\tdoc{i // 10}\n"
                           for i, (a, b) in enumerate(toy_pairs(200, seed=6))))
    cfg = toy_config(tmp_path, tsv, tsv, **{"data.corpora": f"[{{tsv: {tsv}}}]"})
    stats = prepare(cfg)
    assert stats["counts"]["read"] == 200 and stats["dev_pairs"] >= 20


def test_tokenizer_round_trip_and_special_symbols(tmp_path):
    pairs = toy_pairs(200, seed=7)
    pairs += [("Price: 1,250 dollars (about 9%).", "价格：1,250美元（约9%）。")] * 1
    en, zh = write_corpus(tmp_path / "raw", pairs)
    prepare(toy_config(tmp_path, en, zh, **{"data.vocab_size": 500}))
    tok = Tokenizer(tmp_path / "data/spm.model")
    for text in ["价格：1,250美元（约9%）。", "Cat sees dog, “really”!", "未见过的字：鑫龘",
                 "Tab-free text with  ", "ÆØÅ ß ĳ"]:
        expected = text.strip()
        assert tok.decode(tok.encode(expected)) == expected
    for sym in special_symbols("zh"):
        assert tok.pieces(f"a {sym} b").count(sym) == 1
    assert tok.pieces("12345") .count("5") + tok.pieces("12345").count("\u25815") == 1


def test_placeholders_replace_shared_strings():
    rng = np.random.default_rng(0)
    en, zh = add_placeholders("WHO met UNICEF in 2020.", "WHO与UNICEF在2020年会面。", rng)
    assert "WHO" not in en and "UNICEF" not in zh and en.count("<ph") == 2
    assert sorted(p for p in en.split() if p.startswith("<ph")) == \
        sorted(zh[i:i + 5] for i in range(len(zh)) if zh.startswith("<ph", i))


def test_first_occurrences():
    h = np.array([5, 3, 5, 7, 3], np.uint64)
    assert first_occurrences(h).tolist() == [True, True, False, True, False]


def test_own_development_set(tmp_path):
    pairs = toy_pairs(200, seed=8)
    en, zh = write_corpus(tmp_path / "raw", pairs)
    dev_en, dev_zh = write_corpus(tmp_path / "raw", pairs[:30], name="dev")  # also in training
    stats = prepare(toy_config(tmp_path, en, zh, **{"data.dev_english": str(dev_en),
                                                    "data.dev_other": str(dev_zh)}))
    assert stats["dev_pairs"] == 30
    assert (tmp_path / "data/dev.en").read_text().splitlines() == [p[0] for p in pairs[:30]]
    tok = Tokenizer(tmp_path / "data/spm.model")
    offsets = np.load(tmp_path / "data/train.en.off.npy")
    ids = np.fromfile(tmp_path / "data/train.en.bin", dtype=np.uint16)
    trained = {tok.decode(ids[offsets[i]:offsets[i + 1]].tolist())
               for i in np.load(tmp_path / "data/train.rows.npy")}
    assert not trained & {p[0] for p in pairs[:30]}
