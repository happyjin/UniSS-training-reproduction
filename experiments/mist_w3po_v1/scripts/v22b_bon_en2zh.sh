#!/usr/bin/env bash
# v22 experiment 3b (user 2026-12-08: inference on cards 3-7, training on 4-7): the quality-only (BoN, lambda = 0) Talker
# for En->Zh, trained as the En->Zh PA Talker (run_talker_crf.sh verbatim, T1c, 1200 steps, 4 cards, iteration 400
# exported) with only the rows changed (talker_rows --mode bon on the same candidates), then B's read-merged En->Zh test
# text spoken with it (v22_p.sh, variant bonk1 = plemk1 with this Talker), two TTS seeds, and R4 - BON on en.
# Never deletes anything; refuses to overwrite.  Steps: 0 rows (CPU)  1 stop holders 4-7 by PID, train, export i0400
# 2 stop holder 3, speak the en test set  3 latency dumps + analysis  4 holders back on 3-7  5 pack to S3
# Run detached: setsid nohup bash experiments/mist_w3po_v1/scripts/v22b_bon_en2zh.sh > logs/mist_w3po_v1/joint/v22b_run.log 2>&1 < /dev/null 9>&- &
# Checked with bash -n only.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
. experiments/mist_w3po_v1/scripts/joint_lib.sh
V=$JL/v22
A=$JO/v11f_analysis
TC=eval_outputs/mist_w3po_v1/talker_crf
RID=talker_bon_en2zh_v22
ROWS=$TC/rows_en2zh/bon_train16_en2zh_v2p_20261112T204539Z_s02000.pt
CANDS='eval_outputs/mist_w3po_v1/speech/train16_en2zh_v2p_20261112T204539Z_s02000/talker_cands/cands_*.jsonl'
WTRAIN=eval_outputs/mist_w3po_v1/data/windows_en2zh_c2g06_train16_v1/windows_train_online.jsonl
T1C=$PWD/eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss
export EXCLUDE_CARDS="0 1 2" ORCH_TALK_PAIR_GAP_S=30 ORCH_LEDGER_VLLM_GAP_S=30
export PATH=$J/venvs/vllm_omni_030/bin:$PATH
stop() { log "V22B_STOP: $*"; holders_back; exit 1; }
holders_back() {
  for c in 3 4 5 6 7; do
    if [ -n "$(ps -eo args= | awk -v c=$c '$1=="bash" && $2=="scripts/gpu_load/rearm_workload_ckpt.sh" && $3==c')" ]; then log "4: card $c holder loop already there"; continue; fi
    setsid nohup bash scripts/gpu_load/rearm_workload_ckpt.sh $c 180 >> logs/mist_workload_ckpt/card$c.log 2>&1 < /dev/null 9>&- &
    log "4: holder loop for card $c pid $!"; sleep 3
  done
}
free_cards() {   # <cards...>: stop this user's holder loops there by PID, wait for the memory
  local c p kids lp busy i u
  for c in "$@"; do
    lp=$(ps -eo pid=,args= | awk -v c=$c '$2=="bash" && $3=="scripts/gpu_load/rearm_workload_ckpt.sh" && $4==c {print $1}')
    for p in $lp; do
      kids=$(ps -o pid= --ppid $p | tr -d ' ' | tr '\n' ' ')
      kill -TERM $p 2> /dev/null; for k in $kids; do kill -TERM $k 2> /dev/null; done
      log "card $c holder loop $p and supervisor [$kids] stopped"
    done
  done
  for i in $(seq 1 60); do
    busy=0; for c in "$@"; do u=$(nvidia-smi -i $c --query-gpu=memory.used --format=csv,noheader,nounits); [ "$u" -gt 3000 ] && busy=1; done
    [ $busy = 0 ] && return 0; sleep 10
  done
  return 1
}
mkdir -p $V
# 0
if [ ! -e $ROWS ]; then
  CUDA_VISIBLE_DEVICES="" $PY -m experiments.mist_w3po_v1.talker.talker_rows --mode bon --lang cmn --units char --cands "$CANDS" \
    --win $WTRAIN --out $ROWS > $V/rows_bon_en2zh.log 2>&1 || { log "V22B_STOP: rows failed ($(tail -1 $V/rows_bon_en2zh.log | cut -c1-200))"; exit 1; }
fi
log "0: rows $(tr -d '\n ' < $ROWS.json | cut -c1-300)"
# 1
X=$TC/$RID/export_i0400
if [ ! -e $X/uniss/model.safetensors ]; then
  free_cards 4 5 6 7 || stop "cards 4-7 not released"
  TL=$V/train_$RID.log
  [ -e $TL ] && stop "$TL exists (not overwritten)"
  log "1: training $RID on 4,5,6,7"
  RUN_ID=$RID MODE=plem ROWS=$ROWS CARDS=4,5,6,7 MASTER_PORT=29931 OMP_NUM_THREADS=16 bash $SC/run_talker_crf.sh > $TL 2>&1 < /dev/null
  grep -q TALKER_CRF_DONE $TL || stop "training: $(grep -E 'TALKER_CRF_' $TL | tail -1) $(tail -1 $TL | cut -c1-200)"
  CUDA_VISIBLE_DEVICES="" $PY experiments/uniss_qwen3_omni_v1/training/export_e2.py \
    --checkpoint-dir checkpoints/mist_w3po_v1/$RID/iter_0000400 --base $T1C --output $X > $V/export_i400_$RID.log 2>&1 || stop "export of iteration 400 failed"
  log "1: trained -> $X"
fi
# 2
free_cards 3 4 5 6 7 || stop "cards 3-7 not released"
PHASE=bone SETS="en" VARS_Z="-" VARS_E="bonk1" PORT0=24000 bash $SC/v22_p.sh > $V/bone.log 2>&1 || stop "speech run failed ($(tail -1 $V/bone.log | cut -c1-200))"
log "2: en bonk1 done"
# 3
SETS="en" ROWS="BON:__rlbonk1" bash $SC/v21_postproc.sh > $V/postproc_bon_en.log 2>&1
$PY -m experiments.mist_w3po_v1.evaluation.v22_analysis --stage test --crf none --bon-en --out $A/v22_test_b.json > $V/analysis_test_b.log 2>&1 \
  && log "3: analysis written" || log "3: ANALYSIS FAILED ($(tail -1 $V/analysis_test_b.log | cut -c1-200))"
# 4
holders_back
# 5
L=$V/pack_list_v22b.txt
{ echo "# v22 experiment 3b outputs (2026-12-08)"
  for d in $SPD/jtest_ben_*__rlbonk1*; do [ -d $d ] && echo "$d"; done; } > $L
LIST=$L DRY_RUN=0 PAR=4 bash scripts/storage/pack_dirs_to_s3.sh > $V/pack_b.log 2>&1; log "5: pack exit $?"
log "V22B_RUN_DONE"
