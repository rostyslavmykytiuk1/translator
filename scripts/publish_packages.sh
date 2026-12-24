#!/usr/bin/env bash
# Pack both package folders and publish them as one GitHub release, in parts under 2 GB.
#   REPO=owner/name GITHUB_TOKEN=... TAG=packages-v0.1.0 scripts/publish_packages.sh
# Packs dist/lightmt-packages and dist/lightmt-runtime (build them first). The token needs
# write access to the repository (classic "repo" scope, or fine-grained Contents: read and
# write). An existing release with the same tag gets its files replaced.
set -euo pipefail

: "${REPO:?set REPO to the translator repository, e.g. owner/name}"
: "${GITHUB_TOKEN:?set GITHUB_TOKEN}" "${TAG:?set TAG, e.g. packages-v0.1.0}"
DIST=$(realpath "${DIST:-dist}")
for name in lightmt-packages lightmt-runtime; do
    [ -f "$DIST/$name/install.sh" ] || { echo "$DIST/$name is not a package folder" >&2; exit 1; }
done
WORK=$DIST/publish-$TAG
rm -rf "$WORK"  # parts left by a failed run must not be uploaded
mkdir -p "$WORK"
header=$(mktemp)
trap 'rm -f "$header"' EXIT
chmod 600 "$header"
printf 'Authorization: Bearer %s\n' "$GITHUB_TOKEN" > "$header"
API=https://api.github.com/repos/$REPO

echo "== packing"
for name in lightmt-packages lightmt-runtime; do
    tar -C "$DIST" -cf "$WORK/$name.tar" "$name"
    (cd "$WORK" && sha256sum "$name.tar" > "$name.tar.sha256" \
        && split -b 1900M -d -a 1 "$name.tar" "$name.tar.part-" && rm "$name.tar")
done
cat > "$WORK/HOW-TO-INSTALL.txt" <<TXT
lightmt packages $TAG (Linux x86_64)
$(cat "$DIST/lightmt-packages/BUILD_INFO.txt" 2>/dev/null)

Two archives:
  lightmt-packages  training machine (NVIDIA GPU, driver 560 or newer): everything
  lightmt-runtime   machines that only translate (CPU, no PyTorch)

1. Download the files of the archive you need into one folder, skipping the two
   "Source code" files GitHub adds (or run scripts/download_packages.sh). Each part is
   under 2 GB, so the files fit on any USB drive. Copy the folder to the target machine.
2. On the target machine, in that folder (NAME is lightmt-packages or lightmt-runtime):
     cat NAME.tar.part-* > NAME.tar
     sha256sum -c NAME.tar.sha256                     # must print: NAME.tar: OK
     tar -xf NAME.tar
   training machine:
     lightmt-packages/install.sh ~/lightmt
     cd ~/lightmt && scripts/selftest.sh              # must end with "self-test passed"
   translation machine:
     lightmt-runtime/install.sh ~/lightmt-runtime
     cd ~/lightmt-runtime && ./runtime_selftest.sh    # must end with "runtime self-test passed"
3. Continue with GUIDE.md.
TXT

echo "== release $TAG"
# An unknown tag gives an empty answer; then a new release is created below.
id=$(curl -fsS -H @"$header" "$API/releases/tags/$TAG" 2>/dev/null \
     | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])" 2>/dev/null || true)
body=$(python3 -c "import json,sys; print(json.dumps({'tag_name': sys.argv[1], 'name': 'lightmt packages (Linux x86_64) ' + sys.argv[1], 'body': open(sys.argv[2]).read()}))" "$TAG" "$WORK/HOW-TO-INSTALL.txt")
if [ -z "$id" ]; then
    id=$(curl -fsS -H @"$header" -X POST "$API/releases" -d "$body" \
         | python3 -c "import json,sys; print(json.load(sys.stdin)['id'])")
else  # an existing release gets the new title and notes too
    curl -fsS -o /dev/null -H @"$header" -X PATCH "$API/releases/$id" -d "$body"
fi
# Remove every file already on the release, so a re-publish leaves nothing stale. Listed
# first, outside the loop, so a failed listing stops the script.
old_ids=$(curl -fsS -H @"$header" "$API/releases/$id/assets?per_page=100" | python3 -c \
        "import json,sys; print(' '.join(str(a['id']) for a in json.load(sys.stdin)))")
for old in $old_ids; do
    curl -fsS -H @"$header" -X DELETE "$API/releases/assets/$old"
done
cd "$WORK"
for f in HOW-TO-INSTALL.txt *.sha256 *.tar.part-*; do
    curl -fsS -o /dev/null -H @"$header" -H "Content-Type: application/octet-stream" -X POST \
        -T "$WORK/$f" "https://uploads.github.com/repos/$REPO/releases/$id/assets?name=$f"
    echo "uploaded $f"
done
cd "$DIST" && rm -rf "$WORK"
echo "published $TAG"
