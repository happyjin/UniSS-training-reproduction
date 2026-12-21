#!/bin/bash
# Usage: gpurun.sh <cards e.g. 0,1,2 or all> <command...>
# Takes an exclusive lock per card (ascending order, so no deadlock), sets
# CUDA_VISIBLE_DEVICES, runs the command; locks are released when it exits.
# Every GPU job of the 2026-12-21 run goes through this, so 8-card training
# and per-paper inference never overlap on a card.
set -e
C=$1; shift
[ "$C" = all ] && C=0,1,2,3,4,5,6,7
L=/opt/dlami/nvme/jasonleeeli/work/repro_full/locks
cmd=()
for g in $(echo $C | tr , '\n' | sort -n); do cmd+=(flock $L/gpu$g.lock); done
export CUDA_VISIBLE_DEVICES=$C
exec "${cmd[@]}" "$@"
