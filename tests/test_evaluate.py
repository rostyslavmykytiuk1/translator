import json

import numpy as np

from lightmt.config import LanguageConfig, _english
from lightmt.evaluate import main, sample_term, score


def test_score_uses_the_language_tokenizer():
    zh = vars(LanguageConfig(script="[\u4e00-\u9fff]", spaces=False, bleu_tokenize="zh"))
    s = score(["猫看狗。"], ["猫看狗。"], zh)
    assert s["chrf"] == 100.0 and s["bleu"] == 100.0 and "tok:zh" in s["bleu_signature"]


def test_sample_term():
    rng = np.random.default_rng(0)
    en = vars(_english())
    for _ in range(20):
        term = sample_term("The quick brown fox, 2019.", en, rng)
        assert term and all(w in "The quick brown fox" for w in term.split())
    zh = vars(LanguageConfig(script="[\u4e00-\u9fff]", spaces=False))
    for _ in range(20):  # whole tokens only, letters of the script only
        assert sample_term("我爱猫, ok", zh, rng, ["▁我", "爱", "猫", ",", "▁ok"]) in {
            "我爱", "爱猫", "我爱猫"}
    assert sample_term("123", zh, rng, ["▁1", "2", "3"]) is None


def test_evaluate_end_to_end(trained, exported, tmp_path):
    _, data_dir, _ = trained
    result = main(["--model", str(exported), "--english", str(data_dir / "test.en"),
                   "--other", str(data_dir / "test.zh"), "--out", str(tmp_path / "eval"),
                   "--glossary-test", "10", "--speed", "5"])
    assert 0 <= result["to_zh"]["chrf"] <= 100 and "glossary" in result["to_en"]
    saved = json.loads((tmp_path / "eval/scores.json").read_text())
    assert saved["to_en"]["bleu_signature"] == result["to_en"]["bleu_signature"]
    assert (tmp_path / "eval/worst.to_zh.txt").read_text().startswith("chrF")
    # scoring translations made elsewhere
    hyp = tmp_path / "hyp.zh"
    hyp.write_text((data_dir / "test.zh").read_text())
    other = main(["--model", str(exported), "--english", str(data_dir / "test.en"),
                  "--other", str(data_dir / "test.zh"), "--out", str(tmp_path / "eval2"),
                  "--hyp-to-other", str(hyp)])
    assert other["to_zh"]["chrf"] == 100.0


def test_sample_term_never_crosses_a_space():
    rng = np.random.default_rng(0)
    zh = vars(LanguageConfig(script="[\u4e00-\u9fff]", spaces=False))
    for _ in range(30):
        # "爱猫" also occurs later in the text, so only the space rule keeps it out
        term = sample_term("我爱 猫狗 爱猫", zh, rng, ["▁我", "爱", "▁猫", "狗"])
        assert term in {"我爱", "猫狗"}
