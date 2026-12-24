#!/usr/bin/env bash
# Install the lightmt runtime (translation only, no PyTorch) from a folder built by
# scripts/build_runtime.sh; needs no internet.
# Usage (inside the runtime folder): ./install.sh [target folder, default ~/lightmt-runtime]
set -euo pipefail

PKG=$(cd "$(dirname "$0")" && pwd)
TARGET=$(realpath -m "${1:-$HOME/lightmt-runtime}")
export UV_OFFLINE=1 UV_NO_CACHE=1

mkdir -p "$TARGET"
rm -rf "$TARGET/.tools" "$TARGET/selftest-model"
mkdir -p "$TARGET/.tools" "$TARGET/exported"
cp -r "$PKG/python" "$TARGET/.tools/python"
find "$TARGET/.tools/python" -mindepth 1 -maxdepth 1 -type l -delete
cp "$PKG/bin/uv" "$TARGET/.tools/uv"
cp -r "$PKG/selftest-model" "$TARGET/"
cp "$PKG/runtime_selftest.sh" "$PKG/runtime_selftest.py" "$PKG/README.md" "$PKG/GUIDE.md" "$TARGET/"
PY=$(ls -d "$TARGET"/.tools/python/cpython-3.12.*/bin/python3.12 | head -1)
UV="$TARGET/.tools/uv"

cd "$TARGET"
rm -rf .venv
"$UV" venv --quiet --python "$PY" .venv
"$UV" pip install --quiet --python .venv/bin/python --offline --no-index \
    --find-links "$PKG/wheels" -r "$PKG/requirements.txt"
"$UV" pip install --quiet --python .venv/bin/python --offline --no-index --no-deps \
    --find-links "$PKG/wheels" lightmt

echo "done. Put exported models in $TARGET/exported/ and activate with:"
echo "  source $TARGET/.venv/bin/activate"
echo "check it with: cd $TARGET && ./runtime_selftest.sh"
