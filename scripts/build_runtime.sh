#!/usr/bin/env bash
# Build the runtime package folder: translation only (CTranslate2, SentencePiece, NumPy; no
# PyTorch), for machines that only translate with an exported model. Linux x86_64, no
# internet needed on the target. Run from the project root on an online machine with the
# development environment (uv sync --extra cpu):
#   scripts/build_runtime.sh [output folder, default dist/lightmt-runtime]
set -euo pipefail

OUT=$(realpath -m "${1:-dist/lightmt-runtime}")
if [ -e "$OUT" ] && ! [ -f "$OUT/.lightmt-runtime" ]; then
    echo "refusing to overwrite $OUT: it exists and is not an earlier runtime folder" >&2; exit 1
fi
if [ -n "$(git status --porcelain 2>/dev/null)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
    echo "uncommitted changes: commit first (or set ALLOW_DIRTY=1 for a test build)" >&2; exit 1
fi
rm -rf "$OUT"
mkdir -p "$OUT/wheels" "$OUT/bin"
touch "$OUT/.lightmt-runtime"

echo "== uv and a standalone Python 3.12"
cp "$(command -v uv)" "$OUT/bin/uv"
UV_PYTHON_INSTALL_DIR="$OUT/python" uv python install 3.12
find "$OUT/python" -mindepth 1 -maxdepth 1 \( -type l -o -name ".lock" -o -name ".temp" \) \
    -exec rm -rf {} +
PY=$(ls -d "$OUT"/python/cpython-3.12.*/bin/python3.12 | head -1)

echo "== wheels: the translation dependencies only, at the versions in uv.lock"
uv export --frozen --no-hashes --no-emit-project --extra cpu --format requirements-txt \
    | grep -E '^(ctranslate2|numpy|pyyaml|sentencepiece)==' > "$OUT/requirements.txt"
for name in ctranslate2 numpy pyyaml sentencepiece; do  # one numpy line per Python version
    grep -q "^$name==" "$OUT/requirements.txt" || { echo "runtime needs $name" >&2; exit 1; }
done
tmp=$(mktemp -d)
uv venv --quiet --seed --python "$PY" "$tmp/venv"
"$tmp/venv/bin/pip" download --quiet --only-binary=:all: --dest "$OUT/wheels" \
    -r "$OUT/requirements.txt"
rm -rf "$tmp"
uv build --wheel --quiet --out-dir "$OUT/wheels"
scripts/check_wheel.sh "$OUT"/wheels/lightmt-*.whl

echo "== self-test model (a toy model trained in seconds; not for real use)"
uv run python scripts/make_selftest_model.py "$OUT/selftest-model"
cp scripts/runtime_install.sh "$OUT/install.sh"
cp scripts/runtime_selftest.sh scripts/runtime_selftest.py README.md GUIDE.md "$OUT/"
printf 'commit %s\nbuilt %s\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/BUILD_INFO.txt"

du -sh "$OUT" "$OUT"/wheels "$OUT"/python
echo "runtime ready: $OUT"
