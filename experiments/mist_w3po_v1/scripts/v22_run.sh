#!/usr/bin/env bash
# v22 CRF evidence chain (prereg reports/mist_w3po_v1/v22_crf_evidence_prereg.zh-CN.md; user 2026-12-04: cards 3-7 for
# inference, decisions delegated, restart the holder workload when done).  Never deletes anything.
#  0  stop this user's holder workload on cards 3-7 by PID (rearm loop first, then its supervisor: it saves and exits)
#  1  experiment 2 on dev (plemcrf, plemcrf2) and, in parallel, experiment 1 (F6 F8 F10) + experiment 3 (bonk1) on test
#  2  dev choice (v22_analysis --stage dev); the winner on the three test sets (skipped when there is none)
#  3  latency dumps, v22_analysis --stage test
#  4  holder workload back on cards 3-7 (rearm_workload_ckpt.sh, 3 min idle); 5  pack the new speech dirs to S3
# Run detached: setsid nohup bash experiments/mist_w3po_v1/scripts/v22_run.sh > logs/mist_w3po_v1/joint/v22_run.log 2>&1 < /dev/null 9>&- &
# Checked with bash -n and the launchers' DRY_RUN only.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
. experiments/mist_w3po_v1/scripts/joint_lib.sh
V=$JL/v22
A=$JO/v11f_analysis
RT1=joint_v8h6k_20261113T073658Z_s06000
CARDS="3 4 5 6 7"
export EN2ZH_PLEM=eval_outputs/mist_w3po_v1/talker_crf/talker_plem_en2zh_20261114T045019Z/export_i0400
export EXCLUDE_CARDS="0 1 2" ORCH_TALK_PAIR_GAP_S=30 ORCH_LEDGER_VLLM_GAP_S=30
mkdir -p $V
holders_back() {
  for c in $CARDS; do
    setsid nohup bash scripts/gpu_load/rearm_workload_ckpt.sh $c 180 >> logs/mist_workload_ckpt/card$c.log 2>&1 < /dev/null 9>&- &
    log "4: holder loop for card $c pid $!"; sleep 3
  done
}
# 0
for c in $CARDS; do
  lp=$(ps -eo pid=,args= | awk -v c=$c '$2=="bash" && $3=="scripts/gpu_load/rearm_workload_ckpt.sh" && $4==c {print $1}')
  for p in $lp; do
    kids=$(ps -o pid= --ppid $p | tr -d ' ' | tr '\n' ' ')
    kill -TERM $p 2> /dev/null; for k in $kids; do kill -TERM $k 2> /dev/null; done
    log "0: card $c holder loop $p and supervisor [$kids] stopped"
  done
done
for i in $(seq 1 60); do
  busy=0; for c in $CARDS; do u=$(nvidia-smi -i $c --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -gt 3000 ] && busy=1; done
  [ $busy = 0 ] && break; sleep 10
done
log "0: cards $CARDS free=$([ $busy = 0 ] && echo yes || echo NO)"
if [ $busy != 0 ]; then log "V22_STOP: cards not released; nothing launched"; exit 1; fi
# 1
PHASE=crfdev SETS="devz deve" VARS_Z="plemcrf plemcrf2" VARS_E="plemcrf plemcrf2" PORT0=22000 bash $SC/v22_p.sh > $V/crfdev.log 2>&1 & b=$!
sleep 420
PHASE=fx SETS="ami ali en" VARS_Z="c1q0s6 c1q0s8 c1q0s10 bonk1" VARS_E="c1q0s6 c1q0s8 c1q0s10" PORT0=21000 bash $SC/v22_p.sh > $V/fx.log 2>&1 & a=$!
wait $b; log "1: crfdev exit $?"
# 2
SETS="devz deve" ROWS="R5:__rlplem C1:__rlplemcrf C2:__rlplemcrf2" bash $SC/v21_postproc.sh > $V/postproc_dev.log 2>&1
$PY -m experiments.mist_w3po_v1.evaluation.v22_analysis --stage dev --out $A/v22_dev.json > $V/analysis_dev.log 2>&1
CH=$(sed -n 's/^CHOSEN=//p' $V/analysis_dev.log | tail -1); CH=${CH:-none}
log "2: dev choice [$CH] ($(tail -2 $V/analysis_dev.log | head -1 | cut -c1-300))"
if [ $CH != none ]; then
  PHASE=crftest SETS="ami ali en" VARS_Z="$CH" VARS_E="$CH" PORT0=23000 bash $SC/v22_p.sh > $V/crftest.log 2>&1; log "2: crftest exit $?"
fi
wait $a; log "1: fx exit $?"
# 3
SETS="ami ali en" ROWS="F6:__rlc1q0s6 F8:__rlc1q0s8 F10:__rlc1q0s10" bash $SC/v21_postproc.sh > $V/postproc_f.log 2>&1
SETS="ami ali" ROWS="BON:__rlbonk1" bash $SC/v21_postproc.sh > $V/postproc_bon.log 2>&1
[ $CH != none ] && SETS="ami ali en" ROWS="CS:__rl$CH" bash $SC/v21_postproc.sh > $V/postproc_cs.log 2>&1
$PY -m experiments.mist_w3po_v1.evaluation.v22_analysis --stage test --crf $CH --out $A/v22_test.json > $V/analysis_test.log 2>&1 \
  && log "3: analysis written" || log "3: ANALYSIS FAILED ($(tail -1 $V/analysis_test.log | cut -c1-200))"
# 4
holders_back
# 5
L=$V/pack_list_v22.txt
{ echo "# v22 CRF evidence outputs (2026-12-04)"
  for d in $SPD/*__rlc1q0s6* $SPD/*__rlc1q0s8* $SPD/*__rlc1q0s10* $SPD/*__rlbonk1* $SPD/*__rlplemcrf*; do [ -d $d ] && echo "$d"; done; } > $L
LIST=$L DRY_RUN=0 PAR=4 bash scripts/storage/pack_dirs_to_s3.sh > $V/pack.log 2>&1; log "5: pack exit $?"
log "V22_RUN_DONE"
