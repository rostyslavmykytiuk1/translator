"""Train and export the toy model the runtime self-test translates with.
    python scripts/make_selftest_model.py <output folder>"""

import sys
import tempfile
from pathlib import Path

from lightmt.export import export
from lightmt.prepare import prepare
from lightmt.tools.toy import toy_config, toy_pairs, write_corpus
from lightmt.train import train

if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        en, zh = write_corpus(tmp / "raw", toy_pairs(300, seed=1))
        cfg = toy_config(Path("."), tmp, en, zh, **{"train.max_updates": 200,
                                                     "train.eval_every": 100})
        prepare(cfg)
        export(train(cfg, Path(cfg.data.out_dir)), Path(sys.argv[1]))
