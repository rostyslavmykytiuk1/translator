#!/usr/bin/env bash
# Build the training package folder: installs lightmt (data preparation, GPU training,
# export, translation, evaluation) on a Linux x86_64 machine with no internet.
# Run from the project root on an online Linux x86_64 machine:
#   scripts/build_packages.sh [output folder, default dist/lightmt-packages]
# Copy the output folder to the target machine and run install.sh inside it.
set -euo pipefail

OUT=$(realpath -m "${1:-dist/lightmt-packages}")
# Never wipe a folder that is not an earlier package folder (".", ~/Downloads, a USB drive ...).
if [ -e "$OUT" ] && ! [ -f "$OUT/.lightmt-packages" ]; then
    echo "refusing to overwrite $OUT: it exists and is not an earlier package folder" >&2; exit 1
fi
# The packages must match a commit, so a fix is never shipped half-done.
if [ -n "$(git status --porcelain 2>/dev/null)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
    echo "uncommitted changes: commit first (or set ALLOW_DIRTY=1 for a test build)" >&2; exit 1
fi
rm -rf "$OUT"
mkdir -p "$OUT/wheels" "$OUT/bin" "$OUT/project"
touch "$OUT/.lightmt-packages"  # marks the folder as ours, so a failed build can be rerun

echo "== uv and a standalone Python 3.12"
cp "$(command -v uv)" "$OUT/bin/uv"
UV_PYTHON_INSTALL_DIR="$OUT/python" uv python install 3.12
# uv adds a convenience link with an absolute path into this folder; it would break after
# the folder moves, so keep only the real cpython-3.12.<patch> folder.
find "$OUT/python" -mindepth 1 -maxdepth 1 \( -type l -o -name ".lock" -o -name ".temp" \) \
    -exec rm -rf {} +
PY=$(ls -d "$OUT"/python/cpython-3.12.*/bin/python3.12 | head -1)

echo "== package wheels (CUDA 12.6 PyTorch and test tools)"
uv export --frozen --no-hashes --no-emit-project --extra cu126 --group dev \
    --format requirements-txt -o "$OUT/requirements.txt"
tmp=$(mktemp -d)
uv venv --quiet --seed --python "$PY" "$tmp/venv"
"$tmp/venv/bin/pip" download --quiet --only-binary=:all: --dest "$OUT/wheels" \
    --extra-index-url https://download.pytorch.org/whl/cu126 -r "$OUT/requirements.txt"
rm -rf "$tmp"
uv build --wheel --quiet --out-dir "$OUT/wheels"
scripts/check_wheel.sh "$OUT"/wheels/lightmt-*.whl

echo "== project files"
cp -r src configs scripts tests pyproject.toml uv.lock README.md GUIDE.md PLAN.md .python-version \
    "$OUT/project/"
find "$OUT/project" -name __pycache__ -prune -exec rm -rf {} +
cp scripts/packages_install.sh "$OUT/install.sh"
printf 'commit %s\nbuilt %s\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/BUILD_INFO.txt"

du -sh "$OUT" "$OUT"/wheels "$OUT"/python
echo "packages ready: $OUT"
