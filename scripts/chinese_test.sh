#!/usr/bin/env bash
# The English-Chinese test of PLAN.md section 6, on a GPU machine with internet, from the
# project root after `uv sync --extra cu126`. Each step is skipped when its output exists,
# so the script can be run again after an interruption (training resumes from last.pt).
# Extra training settings go in TRAIN_SET, e.g. TRAIN_SET="train.max_tokens=25000 train.accum=1"
set -euo pipefail
CFG="configs/base.yaml configs/zh.yaml"
THREADS=$(nproc)

scripts/get_test_data.sh
[ -f data/enzh/stats.json ] || uv run python -m lightmt.prepare --config $CFG
[ -f runs/enzh/final.pt ] || uv run python -m lightmt.train --config $CFG --set ${TRAIN_SET:-}
# the float32 copy must match PyTorch token for token on FLORES dev (pass criterion 3)
[ -f exported/enzh/model.bin ] || uv run python -m lightmt.export \
    --checkpoint runs/enzh/final.pt --out exported/enzh --threads "$THREADS" \
    --check-english data/raw/flores/dev.en --check-other data/raw/flores/dev.zh \
    --float32-copy exported/enzh-float32 | tee evals-export.txt
uv run python -m lightmt.evaluate --model exported/enzh --threads "$THREADS" \
    --english data/raw/flores/devtest.en --other data/raw/flores/devtest.zh \
    --out evals/enzh-flores --glossary-test 500
uv run python -m lightmt.evaluate --model exported/enzh-float32 --threads "$THREADS" \
    --english data/raw/flores/devtest.en --other data/raw/flores/devtest.zh \
    --out evals/enzh-float32-flores
uv run python -m lightmt.evaluate --model exported/enzh --threads "$THREADS" \
    --english data/enzh/test.en --other data/enzh/test.zh --out evals/enzh-test
[ -f evals/opus-mt/hyp.en ] || uv run --with transformers --with sacremoses \
    python scripts/yardstick_opus_mt.py data/raw/flores/devtest.en data/raw/flores/devtest.zh \
    evals/opus-mt
uv run python -m lightmt.evaluate --model exported/enzh \
    --english data/raw/flores/devtest.en --other data/raw/flores/devtest.zh \
    --out evals/opus-mt-flores --hyp-to-other evals/opus-mt/hyp.zh --hyp-to-en evals/opus-mt/hyp.en
echo "English-Chinese test finished: see evals/"
