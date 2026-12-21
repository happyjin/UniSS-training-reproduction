#!/usr/bin/env bash
# Stage the downloaded Hy-SimulMT-30B-A3B directory the way SimulInfer 0.5.18 expects (QABC guide 7.11 (a)).
# Recovered verbatim from the author's Claude session of 2026-11-12 (session 88583ca0, subagent a00ac8f4);
# only the hard-coded paths became variables. Weights and sub-directories are symlinked, every other file is
# copied, then simulinfer.prepare_model.prepare() rewrites the copied config files in the new directory.
#
# usage: J=<your root> bash stage_hysimulmt_model.sh
#   V    venv with simulinfer installed   (default $J/venvs/hysimulmt)
#   SRC  hf download of tencent/Hy-SimulMT-30B-A3B @ 56c233df75bf09e386aa6282b01730b461afc83f
#   DST  staged copy (must not exist)      (default $J/models/Hy-SimulMT-30B-A3B_simulinfer0518)
set -euo pipefail
: "${J:?set J}"
V=${V:-$J/venvs/hysimulmt}
SRC=${SRC:-$J/models/Hy-SimulMT-30B-A3B}
DST=${DST:-$J/models/Hy-SimulMT-30B-A3B_simulinfer0518}
[ -e "$DST" ] && { echo "exists: $DST"; exit 1; }
SRC="$SRC" DST="$DST" "$V/bin/python" - <<'PY'
import json, os, shutil
from pathlib import Path
src = Path(os.environ["SRC"]).resolve(strict=True)
dst = Path(os.environ["DST"]); dst.mkdir()
for f in src.iterdir():
    if f.name.startswith('.') or '-assets-backup-' in f.name:
        continue
    if f.is_dir() or f.suffix in {'.safetensors', '.bin', '.pt', '.pth'}:
        (dst / f.name).symlink_to(f, target_is_directory=f.is_dir())
    elif f.is_file():
        shutil.copy2(f, dst / f.name)
from simulinfer.prepare_model import prepare
print(prepare(dst))
(dst / 'deployment_source.json').write_text(json.dumps(
    {'source': str(src), 'staged_like': 'simulinfer 0.5.18 deploy.stage_model'}, indent=2))
PY
ls -la "$DST" | head -12
