#!/usr/bin/env bash
# Install the speech-to-text package from a folder built by speech/build.sh; needs no internet.
# Usage (inside the package folder): ./install.sh [target folder, default ~/speech-to-text]
set -euo pipefail

PKG=$(cd "$(dirname "$0")" && pwd)
TARGET=$(realpath -m "${1:-$HOME/speech-to-text}")
export UV_OFFLINE=1 UV_NO_CACHE=1

mkdir -p "$TARGET"
rm -rf "$TARGET/.tools" "$TARGET/models" "$TARGET/licenses"
mkdir -p "$TARGET/.tools"
cp -r "$PKG/python" "$TARGET/.tools/python"
find "$TARGET/.tools/python" -mindepth 1 -maxdepth 1 -type l -delete
cp "$PKG/bin/uv" "$TARGET/.tools/uv"
cp -r "$PKG/models" "$PKG/licenses" "$TARGET/"
cp "$PKG/transcribe.py" "$PKG/sample.wav" "$PKG/README.md" "$TARGET/"
PY=$(ls -d "$TARGET"/.tools/python/cpython-3.12.*/bin/python3.12 | head -1)
UV="$TARGET/.tools/uv"

cd "$TARGET"
rm -rf .venv
"$UV" venv --quiet --python "$PY" .venv
"$UV" pip install --quiet --python .venv/bin/python --offline --no-index \
    --find-links "$PKG/wheels" -r "$PKG/requirements.txt"

for model in parakeet moonshine; do  # both must hear the sample sentence
    text=$(.venv/bin/python transcribe.py --model "$model" sample.wav)
    case "$text" in
        *portrait*) echo "$model: $text" ;;
        *) echo "$model check failed: '$text'" >&2; exit 1 ;;
    esac
done
echo "speech-to-text check passed. Use it with:"
echo "  $TARGET/.venv/bin/python $TARGET/transcribe.py [--model moonshine] FILE..."
