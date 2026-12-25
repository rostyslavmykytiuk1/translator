#!/usr/bin/env bash
# Build the speech-to-text package folder: Python 3.12, the CPU runtimes (sherpa-onnx,
# moonshine-voice; no PyTorch) and two English models, Parakeet TDT-CTC 110M (8-bit) and
# Moonshine v2 Small streaming (8-bit). Linux x86_64; the target needs no internet.
# Run from the project root on an online machine:
#   speech/build.sh [output folder, default dist/speech-to-text]
set -euo pipefail

OUT=$(realpath -m "${1:-dist/speech-to-text}")
if [ -e "$OUT" ] && ! [ -f "$OUT/.speech-to-text" ]; then
    echo "refusing to overwrite $OUT: it exists and is not an earlier package folder" >&2; exit 1
fi
if [ -n "$(git status --porcelain 2>/dev/null)" ] && [ "${ALLOW_DIRTY:-0}" != 1 ]; then
    echo "uncommitted changes: commit first (or set ALLOW_DIRTY=1 for a test build)" >&2; exit 1
fi
rm -rf "$OUT"
mkdir -p "$OUT/wheels" "$OUT/bin" "$OUT/models" "$OUT/licenses"
touch "$OUT/.speech-to-text"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT

echo "== uv and a standalone Python 3.12"
cp "$(command -v uv)" "$OUT/bin/uv"
UV_PYTHON_INSTALL_DIR="$OUT/python" uv python install 3.12
find "$OUT/python" -mindepth 1 -maxdepth 1 \( -type l -o -name ".lock" -o -name ".temp" \) \
    -exec rm -rf {} +
PY=$(ls -d "$OUT"/python/cpython-3.12.*/bin/python3.12 | head -1)

echo "== wheels"
cp speech/requirements.txt "$OUT/"
uv venv --quiet --seed --python "$PY" "$tmp/venv"
"$tmp/venv/bin/pip" download --quiet --only-binary=:all: --dest "$OUT/wheels" \
    -r speech/requirements.txt

echo "== Parakeet TDT-CTC 110M, 8-bit ONNX (converted by the sherpa-onnx project)"
name=sherpa-onnx-nemo-parakeet_tdt_transducer_110m-en-36000-int8
curl -fsSL "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/$name.tar.bz2" \
    | tar -xj -C "$tmp"
mkdir "$OUT/models/parakeet-tdt-ctc-110m"
cp "$tmp/$name"/{encoder,decoder,joiner}.int8.onnx "$tmp/$name/tokens.txt" \
    "$OUT/models/parakeet-tdt-ctc-110m/"
cp "$tmp/$name/test_wavs/0.wav" "$OUT/sample.wav"  # a LibriSpeech sentence (CC BY 4.0)

echo "== Moonshine v2 Small streaming, English, 8-bit (fetched by its own downloader)"
"$tmp/venv/bin/pip" install --quiet --no-index --find-links "$OUT/wheels" \
    -r speech/requirements.txt
"$tmp/venv/bin/python" -I - "$tmp/moonshine" <<'PY'
import sys
from pathlib import Path
from moonshine_voice.download import get_model_for_language
from moonshine_voice.moonshine_api import ModelArch
path, _ = get_model_for_language("en", ModelArch.SMALL_STREAMING, cache_root=Path(sys.argv[1]))
Path(sys.argv[1], "path.txt").write_text(path)
PY
cp -r "$(cat "$tmp/moonshine/path.txt")" "$OUT/models/moonshine-v2-small-en"

echo "== licences and notes"
curl -fsSL https://raw.githubusercontent.com/moonshine-ai/moonshine/main/LICENSE \
    | awk '/^SECTION 1/{f=1} /^SECTION 2/{f=0} f' > "$OUT/licenses/moonshine-MIT.txt"
grep -q "Permission is hereby granted" "$OUT/licenses/moonshine-MIT.txt"
cp speech/NOTICE.txt "$OUT/licenses/"
cp speech/install.sh speech/transcribe.py speech/README.md "$OUT/"
printf 'commit %s\nbuilt %s\n' "$(git rev-parse HEAD 2>/dev/null || echo unknown)" \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" > "$OUT/BUILD_INFO.txt"

du -sh "$OUT" "$OUT"/wheels "$OUT"/models/* "$OUT"/python
echo "speech-to-text ready: $OUT"
