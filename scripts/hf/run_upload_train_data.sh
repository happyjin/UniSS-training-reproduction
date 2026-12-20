#!/usr/bin/env bash
# Pack + upload + verify the training data bundles. Detach it:
#   HF_REPO=<user>/simul-s2st-train-data setsid nohup bash scripts/hf/run_upload_train_data.sh > logs/hf_upload/train_data.log 2>&1 < /dev/null &
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd); cd "$REPO"
J=$(cd "$REPO/../.." && pwd)
PY=${PY:-$J/conda_envs/uniss-eval/bin/python}
STAGE=${STAGE:-$J/work/hf_stage/simul-s2st-train-data}
HF_REPO=${HF_REPO:?set HF_REPO=<user>/simul-s2st-train-data}
echo "START $(date -u +%FT%TZ) stage=$STAGE repo=$HF_REPO"
$PY scripts/hf/pack_bundles.py --spec scripts/hf/train_data_bundles.json --stage "$STAGE"
[ -e "$STAGE/README.md" ] || cp -p scripts/hf/README_train_data.md "$STAGE/README.md"
for i in 1 2 3; do
  if $PY scripts/hf/upload_folder.py --stage "$STAGE" --repo "$HF_REPO" --repo-type dataset --workers 8; then echo "DONE $(date -u +%FT%TZ)"; exit 0; fi
  echo "upload attempt $i failed $(date -u +%FT%TZ); retrying in 120 s"; sleep 120
done
echo "FAILED $(date -u +%FT%TZ)"; exit 1
