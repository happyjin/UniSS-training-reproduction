#!/usr/bin/env bash
# Stage + upload + verify the paper checkpoints. Detach it:
#   setsid nohup bash scripts/hf/run_upload_checkpoints.sh > logs/hf_upload/checkpoints.log 2>&1 < /dev/null &
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
J=$(cd "$REPO/../.." && pwd)
PY=${PY:-$J/conda_envs/uniss-eval/bin/python}
STAGE=${STAGE:-$J/work/hf_stage/simul-s2st-checkpoints}
HF_REPO=${HF_REPO:?set HF_REPO=<user>/simul-s2st-checkpoints}
echo "START $(date -u +%FT%TZ) stage=$STAGE repo=$HF_REPO"
STAGE=$STAGE bash scripts/hf/stage_checkpoints.sh
[ -e "$STAGE/README.md" ] || cp -p scripts/hf/README_checkpoints.md "$STAGE/README.md"
for i in 1 2 3; do
  if $PY scripts/hf/upload_folder.py --stage "$STAGE" --repo "$HF_REPO" --workers 8; then echo "DONE $(date -u +%FT%TZ)"; exit 0; fi
  echo "upload attempt $i failed $(date -u +%FT%TZ); retrying in 120 s"; sleep 120
done
echo "FAILED $(date -u +%FT%TZ)"; exit 1
