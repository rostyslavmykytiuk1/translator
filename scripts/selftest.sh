#!/usr/bin/env bash
# Check an installed copy with no network: run the tests, then prepare, train, export and
# translate a tiny toy corpus. Run from the installed project folder:
#   scripts/selftest.sh
set -euo pipefail

# Cut the network completely where Linux allows it (a private network namespace with no
# interfaces); otherwise block web access through an unreachable proxy.
if [ -z "${LIGHTMT_NO_NET:-}" ] && unshare -rn true 2>/dev/null; then
    echo "running with the network cut off"
    exec env LIGHTMT_NO_NET=1 unshare -rn "$0" "$@"
fi
export UV_OFFLINE=1 HF_HUB_OFFLINE=1
export http_proxy=http://127.0.0.1:9 https_proxy=http://127.0.0.1:9
export HTTP_PROXY=$http_proxy HTTPS_PROXY=$https_proxy no_proxy= NO_PROXY=
PY=.venv/bin/python

$PY -m pytest -q tests
$PY scripts/selftest.py
