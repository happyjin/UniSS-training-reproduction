#!/usr/bin/env bash
# Keep one workload armed on one card, saving ONLY its latest checkpoint (user 2026-12-04) in
# checkpoints/gpu_load_workload/v1/card<N>/ and resuming from it on every restart; the trainer deletes
# only its own older step_* dirs in that card dir (see train_mist_workload.py --save-dir).
#   bash scripts/gpu_load/rearm_workload_ckpt.sh <card> [idle_seconds=180] [first_idle_seconds=idle]
# Stop: kill this script's PID first, then the supervisor (SIGTERM -> the worker saves and exits).
set -u
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
c=$1; idle=${2:-180}; first=${3:-$idle}
SAVE=checkpoints/gpu_load_workload/v1
BASE=/opt/dlami/nvme/jasonleeeli/local_models/thinker_gstar_o2_20261029b_thinker_merged
i=$first
while true; do
  echo "[$(date -u '+%F %T')] arm card $c (idle ${i}s), latest-only checkpoints in $SAVE/card$c"
  bash scripts/gpu_load/run_mist_workload.sh --devices "$c" --wait-idle --idle-seconds "$i" --max-used-mib 0 \
    --base "$BASE" --save-dir "$SAVE" --save-every 200
  echo "[$(date -u '+%F %T')] workload on card $c exited with $?"
  i=$idle
  sleep 30
done
