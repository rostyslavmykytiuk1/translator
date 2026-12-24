"""Shared test data: the toy corpus of lightmt.tools.toy and a tiny model trained on it once
per test session."""

from __future__ import annotations

from pathlib import Path

import pytest

from lightmt.tools import toy
from lightmt.tools.toy import toy_pairs, write_corpus

ROOT = Path(__file__).resolve().parents[1]
__all__ = ["ROOT", "toy_config", "toy_pairs", "write_corpus"]


def toy_config(tmp: Path, en: Path, zh: Path, **overrides):
    return toy.toy_config(ROOT, tmp, en, zh, **overrides)


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    """(config, data folder, final.pt) of a tiny model trained on 400 toy pairs."""
    from lightmt.prepare import prepare
    from lightmt.train import train

    tmp = tmp_path_factory.mktemp("trained")
    en, zh = write_corpus(tmp / "raw", toy_pairs(440, seed=1))
    cfg = toy_config(tmp, en, zh)
    prepare(cfg)
    final = train(cfg, Path(cfg.data.out_dir))
    return cfg, Path(cfg.data.out_dir), final


@pytest.fixture(scope="session")
def exported(trained, tmp_path_factory):
    from lightmt.export import export

    _, _, final = trained
    out = tmp_path_factory.mktemp("exported") / "enzh"
    export(final, out)
    return out
