#!/usr/bin/env bash
# Check an installed runtime with no network: translate with the toy self-test model.
# Run from the installed runtime folder: ./runtime_selftest.sh
set -euo pipefail
if [ -z "${LIGHTMT_NO_NET:-}" ] && unshare -rn true 2>/dev/null; then
    echo "running with the network cut off"
    exec env LIGHTMT_NO_NET=1 unshare -rn "$0" "$@"
fi
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy no_proxy= NO_PROXY=
.venv/bin/python runtime_selftest.py
