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


def test_held_out_pairs_follow_the_length_limit(tmp_path):
    pairs = toy_pairs(200, seed=9) + toy_pairs(150, seed=20, min_words=70, max_words=80)
    en, zh = write_corpus(tmp_path / "raw", pairs)
    stats = prepare(toy_config(tmp_path, en, zh))
    tok = Tokenizer(tmp_path / "data/spm.model")
    for part in ("dev", "test"):
        lines = (tmp_path / f"data/{part}.en").read_text().splitlines()
        assert len(lines) == stats[f"{part}_pairs"]
        assert all(len(tok.encode(x)) <= 64 for x in lines)
    assert any(k.startswith("dropped from the") for k in stats["counts"])


def test_large_documents_are_not_put_whole_into_held_out_sets(tmp_path):
    tsv = tmp_path / "pairs.tsv"
    pairs = toy_pairs(400, seed=10)
    tsv.write_text("".join(f"{a}\t{b}\t{'big' if i < 300 else f'd{i}'}\n"
                           for i, (a, b) in enumerate(pairs)) + "\n")  # and a blank last line
    cfg = toy_config(tmp_path, tsv, tsv, **{"data.corpora": f"[{{tsv: {tsv}}}]"})
    stats = prepare(cfg)
    assert stats["dev_pairs"] <= 20 and stats["test_pairs"] <= 20
    assert stats["counts"]["dropped: empty side"] == 1
    missing = stats["counts"].get("held-out pairs missing: documents too large for the sets", 0)
    assert missing == 40 - stats["dev_pairs"] - stats["test_pairs"]


def test_placeholders_never_end_up_on_one_side():
    rng = np.random.default_rng(0)
    for _ in range(20):
        en, zh = add_placeholders("COVID-19 is not just COVID.", "新冠COVID-19不同。", rng)
        assert sorted(p for p in en.split() if "<ph" in p) == [] or \
            {en[i:i + 5] for i in range(len(en)) if en.startswith("<ph", i)} == \
            {zh[i:i + 5] for i in range(len(zh)) if zh.startswith("<ph", i)}


def test_heavier_corpus_keeps_its_weight_through_deduplication(tmp_path):
    pairs = toy_pairs(150, seed=11)
    en1, zh1 = write_corpus(tmp_path / "raw", pairs, name="general")
    en2, zh2 = write_corpus(tmp_path / "raw", pairs[:50], name="field")  # repeats 50 pairs
    cfg = toy_config(tmp_path, en1, zh1, **{
        "data.corpora": f"[{{english: {en1}, other: {zh1}}}, "
                        f"{{english: {en2}, other: {zh2}, weight: 3}}]"})
    stats = prepare(cfg)
    assert stats["counts"]["dropped: duplicate"] == 50
    # the 50 shared pairs keep weight 3 (not 1) unless held out; without the fix: 0 extra rows
    assert stats["train_rows"] - stats["train_pairs"] >= 2 * 25


def test_held_out_sets_from_small_documents(tmp_path):
    tsv = tmp_path / "pairs.tsv"
    pairs = toy_pairs(700, seed=12)
    tsv.write_text("".join(f"{a}\t{b}\td{i // 7}\n" for i, (a, b) in enumerate(pairs)))
    stats = prepare(toy_config(tmp_path, tsv, tsv, **{"data.corpora": f"[{{tsv: {tsv}}}]"}))
    assert 14 <= stats["dev_pairs"] <= 20 and 14 <= stats["test_pairs"] <= 20
