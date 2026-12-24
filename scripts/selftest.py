"""End-to-end check without network access: prepare, train, export and translate a tiny toy
corpus. Run by scripts/selftest.sh from the installed project folder."""

import tempfile
from pathlib import Path

from lightmt.export import export
from lightmt.prepare import prepare
from lightmt.tools.toy import toy_config, toy_pairs, write_corpus
from lightmt.train import train
from lightmt.translate import Translator


def main() -> None:
    with tempfile.TemporaryDirectory() as folder:  # removed afterwards, even on failure
        tmp = Path(folder)
        en, zh = write_corpus(tmp / "raw", toy_pairs(300, seed=1))
        cfg = toy_config(Path("."), tmp, en, zh, **{"train.max_updates": 20,
                                                     "train.eval_every": 10})
        prepare(cfg)
        final = train(cfg, Path(cfg.data.out_dir))
        export(final, tmp / "exported")
        out = Translator(tmp / "exported").translate("The cat sees a dog.\n\nBig fish.", to="zh")
        assert out.count("\n") == 2, out
    print("self-test passed: prepare, train, export and translation all ran without network")


if __name__ == "__main__":  # required: data preparation starts worker processes with spawn
    main()
