#!/usr/bin/env bash
# v21 unattended chain for the night of 2026-12-03 (user asleep; decisions delegated). Each step logs and the chain
# goes on to the later steps when one fails. Never deletes anything.
#  A  wait for the check-2 runs (logs/mist_w3po_v1/joint/v21fr/DONE_all), latency dumps of F2 / F4, the full analysis
#  B  budget sweep: train (drops 0.1 0.2 0.4), then evaluate
#  C  latency dumps of the budget rows
#  D  pack the run outputs into tars on S3 (scripts/storage/pack_dirs_to_s3.sh, verified through the mount)
#  E  the no-checkpoint training workload, one instance per card, each starting once its card has been idle 10 min
# Run detached: setsid nohup bash experiments/mist_w3po_v1/scripts/v21_night.sh > logs/mist_w3po_v1/v21_budget/night.log 2>&1 < /dev/null 9>&- &
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
. experiments/mist_w3po_v1/scripts/joint_lib.sh
B=logs/mist_w3po_v1/v21_budget
RT1=joint_v8h6k_20261113T073658Z_s06000
V=logs/mist_w3po_v1/joint/v21fr
mkdir -p $B
# A
until [ -e $V/DONE_all ] || ls $V/FAILED_all_* > /dev/null 2>&1 || ! kill -0 ${V2_PID:-432829} 2> /dev/null; do sleep 60; done
log "A: check-2 runs over ($(ls $V | grep -E 'DONE|FAILED' | tr '\n' ' '))"
SETS="devz deve ami ali en" ROWS="F2:__rlc1q0s2 F4:__rlc1q0s4" bash $SC/v21_postproc.sh > $B/night_postproc_f.log 2>&1
$PY -m experiments.mist_w3po_v1.evaluation.v21_rate_analysis --out $JO/v11f_analysis/v21_rate_final.json > $B/night_rate_analysis.log 2>&1 \
  && log "A: analysis written" || log "A: ANALYSIS FAILED ($(tail -1 $B/night_rate_analysis.log | cut -c1-200))"
# B
[ -e $V/DONE_all ] || touch $B/NOTE_check2_not_all_done
if [ ! -e $V/DONE_all ]; then log "B: check-2 marker missing; training waits only for free memory"; fi
PHASE=train DROPS="0.1 0.2 0.4" bash $SC/v21_budget_sweep.sh > $B/train.log 2>&1; log "B: train phase exit $?"
PHASE=eval DROPS="0.1 0.2 0.4" bash $SC/v21_budget_sweep.sh > $B/eval.log 2>&1; log "B: eval phase exit $?"
# C
SETS="devz deve ami ali en" ROWS="B01:__rlplemk1b01 B02:__rlplemk1b02 B04:__rlplemk1b04" bash $SC/v21_postproc.sh > $B/night_postproc_b.log 2>&1
log "C: budget latency dumps done"
# D
L=$B/pack_list_v21.txt
{
  echo "# v21 rate checks and budget sweep outputs (2026-12-03)"
  for n in jdev_bz jdev_be jtest_bami jtest_bali jtest_ben; do
    for sfx in __rlc1q0s2 __rlc1q0s3 __rlc1q0s4 __rlplemk1b01 __rlplemk1b02 __rlplemk1b04; do
      for t in "" _tts2; do d=eval_outputs/mist_w3po_v1/speech/${n}_${RT1}${sfx}${t}; [ -d $d ] && echo "$d"; done
    done
  done
  [ -d eval_outputs/mist_w3po_v1/speech/v21_devz_widecands ] && echo eval_outputs/mist_w3po_v1/speech/v21_devz_widecands
  for d in checkpoints/mist_w3po_v1/talker_plem_*_v21; do [ -d $d ] && echo "$d"; done
} > $L
log "D: packing $(grep -vc '^#' $L) directories to S3"
LIST=$L DRY_RUN=0 PAR=4 bash scripts/storage/pack_dirs_to_s3.sh > $B/night_pack.log 2>&1; log "D: pack exit $? (see $B/night_pack.log)"
# E
mkdir -p logs/mist_workload_v21
for c in 0 1 2 3 4 5 6 7; do
  setsid nohup bash scripts/gpu_load/run_mist_workload.sh --devices $c --wait-idle --idle-seconds 600 --max-used-mib 0 \
    > logs/mist_workload_v21/card$c.log 2>&1 < /dev/null 9>&- &
  log "E: workload for card $c pid $!"
  sleep 5
done
log "V21_NIGHT_DONE"
