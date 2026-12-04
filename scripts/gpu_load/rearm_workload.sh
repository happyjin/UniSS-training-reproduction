#!/usr/bin/env bash
# Keep one no-checkpoint workload armed on one card: whenever the instance exits (it yields when a real job lands on
# the card), wait and start a new one, which again waits for the card to be idle.  Stop: kill this script's PID.
#   bash scripts/gpu_load/rearm_workload.sh <card> [idle_seconds=180]
set -u
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
c=$1; idle=${2:-180}
while true; do
  echo "[$(date -u '+%F %T')] arm card $c (idle ${idle}s)"
  bash scripts/gpu_load/run_mist_workload.sh --devices "$c" --wait-idle --idle-seconds "$idle" --max-used-mib 0 --base /opt/dlami/nvme/jasonleeeli/local_models/thinker_gstar_o2_20261029b_thinker_merged
  echo "[$(date -u '+%F %T')] workload on card $c exited with $?"
  sleep 30
done
