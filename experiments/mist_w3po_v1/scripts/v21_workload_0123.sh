#!/usr/bin/env bash
# 2026-12-03 22:30 UTC, user: this session holds cards 0-3 (another session holds 4-7); the no-checkpoint workload
# starts on each of cards 0-3 once that card has been idle 3 min.  Starts after the GPU part of v21_night.sh (step B)
# so that the workload cannot take a card in a gap between this session's own trainings / evaluations.  Step E of the
# running v21_night.sh (all 8 cards, 10 min) is superseded: its waiting launchers are stopped by PID as soon as they
# appear in night.log.  Never deletes anything.
# Run detached: setsid nohup bash experiments/mist_w3po_v1/scripts/v21_workload_0123.sh > logs/mist_workload_v21/takeover.log 2>&1 < /dev/null &
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
N=logs/mist_w3po_v1/v21_budget/night.log
NIGHT_PID=${NIGHT_PID:-2777324}
L=logs/mist_workload_v21
mkdir -p $L
log() { echo "$(date -u +%FT%TZ) $*"; }
until grep -q "B: eval phase exit" $N || ! kill -0 $NIGHT_PID 2> /dev/null; do sleep 30; done
log "GPU part of the night chain over ($(grep -c . $N) log lines; chain alive: $(kill -0 $NIGHT_PID 2> /dev/null && echo yes || echo no))"
for c in 0 1 2 3; do
  setsid nohup bash scripts/gpu_load/run_mist_workload.sh --devices $c --wait-idle --idle-seconds 180 --max-used-mib 0 \
    > $L/card${c}_3min.log 2>&1 < /dev/null &
  log "workload launcher for card $c pid $! (3 min idle)"
  sleep 5
done
# stop the superseded step-E launchers (own processes, own sessions) as they are logged
declare -A seen
while :; do
  while read -r p; do
    [ -n "$p" ] && [ -z "${seen[$p]:-}" ] || continue
    seen[$p]=1
    if kill -0 "$p" 2> /dev/null && tr '\0' ' ' < /proc/$p/cmdline | grep -q "run_mist_workload.sh.*--idle-seconds 600"; then
      kill -TERM -- -"$p" 2> /dev/null; log "stopped superseded step-E launcher $p"
    fi
  done < <(grep -o "E: workload for card [0-9] pid [0-9]*" $N | awk '{print $NF}')
  if grep -q V21_NIGHT_DONE $N || ! kill -0 $NIGHT_PID 2> /dev/null; then
    [ "${last:-0}" = 1 ] && break; last=1; sleep 3; continue
  fi
  sleep 2
done
log "TAKEOVER_DONE"
