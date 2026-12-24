#!/usr/bin/env bash
# Download package archive parts from the private GitHub release and check them. The parts
# (each under 2 GB, so they fit any USB drive) are kept; join them on the target machine as
# HOW-TO-INSTALL.txt says. Needs a GitHub token that can read the repository:
#   REPO=owner/name GITHUB_TOKEN=... scripts/download_packages.sh [output folder, default .]
# Optional: TAG (default: the latest release), ONLY (download only names matching a pattern,
# e.g. ONLY=runtime for the translation-only archive).
set -euo pipefail

: "${REPO:?set REPO to the translator repository, e.g. owner/name}"
OUT=$(realpath -m "${1:-.}")
: "${GITHUB_TOKEN:?set GITHUB_TOKEN to a token that can read $REPO}"
mkdir -p "$OUT"
header=$(mktemp)                       # the token goes in a file, not on the command line
trap 'rm -f "$header" "$OUT/.release.json" "$OUT/.assets.txt"' EXIT
chmod 600 "$header"
printf 'Authorization: Bearer %s\n' "$GITHUB_TOKEN" > "$header"
release=${TAG:+tags/$TAG}

curl -fsS -H @"$header" -H "Accept: application/vnd.github+json" \
    "https://api.github.com/repos/$REPO/releases/${release:-latest}" > "$OUT/.release.json"
python3 - "$OUT/.release.json" "${ONLY:-}" > "$OUT/.assets.txt" <<'PY'
import json, re, sys
release, only = json.load(open(sys.argv[1])), sys.argv[2]
print("release:", release["tag_name"], file=sys.stderr)
for a in release["assets"]:
    if not only or re.search(only, a["name"]) or a["name"] == "HOW-TO-INSTALL.txt":
        print(a["id"], a["name"], a["size"])
PY
if [ -z "${ONLY:-}" ]; then  # parts this release does not have are left from another one
    for f in "$OUT"/lightmt-*.tar.part-*; do
        [ -e "$f" ] || continue
        grep -q " $(basename "$f") " "$OUT/.assets.txt" || rm -f "$f" "$OUT/.$(basename "$f").id"
    done
fi
while read -r id name size; do
    # .<name>.id records which release file a local copy came from (ids change on every
    # upload): a copy from another release or upload is replaced, never kept or resumed.
    have=""
    if [ -f "$OUT/$name" ]; then have=$(wc -c < "$OUT/$name" | tr -d ' '); fi
    if [ -n "$have" ] && { [ "$(cat "$OUT/.$name.id" 2>/dev/null)" != "$id" ] || [ "$have" -gt "$size" ]; }; then
        rm -f "$OUT/$name"; have=""
    fi
    if [ "$have" = "$size" ]; then
        echo "already have $name"; continue
    fi
    echo "$id" > "$OUT/.$name.id"
    echo "downloading $name ($((size / 1000000)) MB)"
    for attempt in 1 2 3 4 5; do  # a dropped connection resumes where it stopped
        curl -fL -C - -H @"$header" -H "Accept: application/octet-stream" \
            -o "$OUT/$name" "https://api.github.com/repos/$REPO/releases/assets/$id" && break
        if [ "$attempt" = 5 ]; then
            echo "download of $name failed; run this script again to resume" >&2; exit 1
        fi
        echo "connection problem; retrying $name ($((attempt + 1)) of 5)"; sleep 5
    done
done < "$OUT/.assets.txt"

cd "$OUT"
checked=0
for name in lightmt-packages lightmt-runtime; do  # check each archive's parts as one stream
    ls "$name".tar.part-* >/dev/null 2>&1 || continue
    expected=$(cut -d' ' -f1 "$name.tar.sha256")
    actual=$(cat "$name".tar.part-* | sha256sum | cut -d' ' -f1)
    if [ "$expected" != "$actual" ]; then
        echo "checksum mismatch: delete the $name.tar.part-* files and run again" >&2; exit 1
    fi
    echo "$name: parts checked, OK"
    checked=1
done
[ "$checked" = 1 ] || { echo "no archive parts downloaded" >&2; exit 1; }
echo "Copy this folder to the target machine and follow HOW-TO-INSTALL.txt"
