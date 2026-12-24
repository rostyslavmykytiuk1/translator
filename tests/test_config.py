import pytest

from conftest import ROOT
from lightmt.config import (
    Config,
    ConfigError,
    ModelConfig,
    load_config,
    model_dims,
    size_for_pairs,
    updates_for_size,
    vocab_for_pairs,
)


def test_base_config_is_the_defaults():
    xx = ROOT / "configs/xx.yaml"
    assert load_config(xx) == load_config(ROOT / "configs/base.yaml", xx)


def test_language_files_load():
    zh = load_config(ROOT / "configs/base.yaml", ROOT / "configs/zh.yaml")
    assert zh.lang == "zh" and not zh.languages["zh"].spaces and "en" in zh.languages
    xx = load_config(ROOT / "configs/base.yaml", ROOT / "configs/xx.yaml")
    assert xx.lang == "xx" and xx.languages["en"].abbreviations


def test_size_table():
    assert size_for_pairs(100_000) == "small"
    assert size_for_pairs(2_000_000) == "base"
    assert size_for_pairs(20_000_000) == "large"
    assert vocab_for_pairs(100_000) == 8000 and vocab_for_pairs(300_000) == 16000
    assert vocab_for_pairs(20_000_000) == 32000
    assert updates_for_size("large") == 200_000 and updates_for_size("base") == 100_000


def test_explicit_settings_override_the_table():
    size, dims = model_dims(ModelConfig(size="auto", dec_layers=6), 20_000_000)
    assert size == "large" and dims["dec_layers"] == 6 and dims["d_model"] == 768
    with pytest.raises(ConfigError):
        model_dims(ModelConfig(size="base", heads=7), 1)


@pytest.mark.parametrize("override", ["lang=en", "lang=X1", "model.size=huge",
                                      "train.precision=fp16", "train.max_tokens=100",
                                      "data.corpora=[{english: a.en}]"])
def test_impossible_settings_are_refused(override):
    with pytest.raises(ConfigError):
        load_config(ROOT / "configs/base.yaml", ROOT / "configs/xx.yaml", overrides=[override])


def test_missing_language_rules_are_refused():
    with pytest.raises(ConfigError):
        load_config(overrides=["lang=zz"])
    assert isinstance(Config(), Config)


def test_position_table_must_hold_the_longest_sentence():
    with pytest.raises(ConfigError, match="max_positions"):
        load_config(ROOT / "configs/xx.yaml", overrides=["model.max_positions=200"])
