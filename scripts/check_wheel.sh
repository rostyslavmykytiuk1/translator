#!/usr/bin/env bash
# The lightmt wheel must hold every source module (a .gitignore rule can drop a folder).
set -euo pipefail
python3 - "$1" <<'PY'
import pathlib, sys, zipfile
inside = {n for n in zipfile.ZipFile(sys.argv[1]).namelist() if n.endswith(".py")}
expected = {str(p.relative_to("src")) for p in pathlib.Path("src/lightmt").rglob("*.py")}
missing = sorted(expected - inside)
sys.exit(f"wheel is missing: {missing}" if missing else 0)
PY
