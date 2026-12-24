#!/usr/bin/env bash
# Download the English-Chinese test data (PLAN.md section 6) into data/raw. Needs internet;
# run from the project root. Never part of a package archive.
#   UN Parallel Corpus v1.0 (Ziemski et al. 2016; free to use with citation)
#   ParaCrawl v9 (CC0 for the collection; the texts keep their own copyright)
#   News Commentary v16 (from the WMT shared tasks)
#   FLORES-200 dev and devtest (CC BY-SA 4.0; evaluation only, never trained on)
set -euo pipefail
RAW=data/raw
mkdir -p "$RAW/flores"

opus() {  # url, name: unpack the .en and .zh files of an OPUS zip to $RAW/<name>.{en,zh}
    local url=$1 name=$2
    if [ -f "$RAW/$name.en" ] && [ -f "$RAW/$name.zh" ]; then echo "have $name"; return; fi
    curl -fL --retry 5 -C - -o "$RAW/$name.zip" "$url"
    python3 - "$RAW/$name.zip" "$RAW/$name" <<'PY'
import shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as z:
    for side in ("en", "zh"):
        [member] = [n for n in z.namelist() if n.endswith(f".{side}")]
        with z.open(member) as src, open(f"{sys.argv[2]}.{side}", "wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 24)
PY
    rm "$RAW/$name.zip"
    echo "$name: $(wc -l < "$RAW/$name.en") pairs"
}

opus https://object.pouta.csc.fi/OPUS-UNPC/v1.0/moses/en-zh.txt.zip unpc
opus https://object.pouta.csc.fi/OPUS-ParaCrawl/v9/moses/en-zh.txt.zip paracrawl
opus https://object.pouta.csc.fi/OPUS-News-Commentary/v16/moses/en-zh.txt.zip news

if [ ! -f "$RAW/flores/devtest.zh" ]; then
    curl -fL --retry 5 -o "$RAW/flores.tar.gz" https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz
    tmp=$(mktemp -d)
    tar -xzf "$RAW/flores.tar.gz" -C "$tmp"
    for split in dev devtest; do
        cp "$tmp"/flores200_dataset/$split/eng_Latn.$split "$RAW/flores/$split.en"
        cp "$tmp"/flores200_dataset/$split/zho_Hans.$split "$RAW/flores/$split.zh"
    done
    rm -rf "$tmp" "$RAW/flores.tar.gz"
fi
wc -l "$RAW"/flores/*
