#!/usr/bin/env bash
# v23 (user 2026-12-09: train on cards 4-7, results first, the user decides what enters the paper): the Talker of the
# local-only teacher (talker/local_teacher.py: the node potential normalised per block, no backward message, its price
# bisected to PL-EM's budget), both directions, trained as the PA Talkers (run_talker_crf.sh verbatim, T1c, 1200 steps,
# 4 cards; En->Zh exported at iteration 400) with only the rows changed, then B's read-merged test text spoken with
# it (v22_p.sh, variant localk1 = plemk1 with this Talker; ami ali en, two TTS seeds) and R4 / BON / R2 against it.
# Other users' jobs sit on the cards (about 15 GiB each): nothing is stopped; the two trainings run one after the
# other (PL-EM peak 56 GiB a card), the orchestrators place the speech jobs within the free memory (cards 0 1 2 excluded).
# Never deletes anything; refuses to overwrite.  Steps: 0 rows  1 trainings  2 speech  3 latency dumps + analysis  5 pack
# Run detached: setsid nohup bash experiments/mist_w3po_v1/scripts/v23_local.sh > logs/mist_w3po_v1/joint/v23_run.log 2>&1 < /dev/null 9>&- &
# Checked with bash -n only.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
. experiments/mist_w3po_v1/scripts/joint_lib.sh
V=$JL/v23
A=$JO/v11f_analysis
TC=eval_outputs/mist_w3po_v1/talker_crf
T1C=$PWD/eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss
export EXCLUDE_CARDS="0 1 2" ORCH_TALK_PAIR_GAP_S=30 ORCH_LEDGER_VLLM_GAP_S=30
export PATH=$J/venvs/vllm_omni_030/bin:$PATH
stop() { log "V23_STOP: $*"; exit 1; }
mkdir -p $V $TC/v23_local
rows_of() { echo $TC/v23_local/rows_local_$1.pt; }
cands_of() { [ $1 = zh2en ] && echo 'eval_outputs/mist_w3po_v1/speech/train16_crf_v2p_s3000_finalpost_c2g06/talker_cands/cands_*.jsonl' \
  || echo 'eval_outputs/mist_w3po_v1/speech/train16_en2zh_v2p_20261112T204539Z_s02000/talker_cands/cands_*.jsonl'; }
exp_of() { [ $1 = en2zh ] && echo $TC/talker_local_$1_v23/export_i0400 || echo $TC/talker_local_$1_v23/export; }
# 0
for d in zh2en en2zh; do
  R=$(rows_of $d); [ -e $R ] && continue
  X=""; [ $d = en2zh ] && X="--lang cmn --units char"
  ( CUDA_VISIBLE_DEVICES="" $PY -m experiments.mist_w3po_v1.talker.local_teacher --rows --cands "$(cands_of $d)" \
      --win eval_outputs/mist_w3po_v1/data/windows_${d}_c2g06_train16_v1/windows_train_online.jsonl $X --out $R > $V/rows_local_$d.log 2>&1 ) &
done
wait
for d in zh2en en2zh; do [ -s $(rows_of $d) ] || stop "rows $d failed ($(tail -n 1 $V/rows_local_$d.log | cut -c1-200))"; log "0: rows $d $(tr -d '\n ' < $(rows_of $d).json | cut -c1-260)"; done
# 1
k=0
for d in zh2en en2zh; do
  r=talker_local_${d}_v23; X=$(exp_of $d); k=$((k + 1))
  [ -e $X/uniss/model.safetensors ] && continue
  TL=$V/train_$r.log; [ -e $TL ] && stop "$TL exists (not overwritten)"
  for c in 4 5 6 7; do   # room for the PL-EM peak next to the other users' jobs
    u=$(nvidia-smi -i $c --query-gpu=memory.used --format=csv,noheader,nounits)
    [ "$u" -le $((143771 - 62000)) ] || stop "card $c holds $u MiB: no room for the training"
  done
  log "1: training $r on 4,5,6,7"
  RUN_ID=$r MODE=plem ROWS=$(rows_of $d) CARDS=4,5,6,7 MASTER_PORT=$((29940 + k)) OMP_NUM_THREADS=16 bash $SC/run_talker_crf.sh > $TL 2>&1 < /dev/null
  grep -q TALKER_CRF_DONE $TL || stop "training $r: $(grep -E 'TALKER_CRF_' $TL | tail -n 1) $(tail -n 1 $TL | cut -c1-200)"
  if [ $d = en2zh ]; then
    CUDA_VISIBLE_DEVICES="" $PY experiments/uniss_qwen3_omni_v1/training/export_e2.py \
      --checkpoint-dir checkpoints/mist_w3po_v1/$r/iter_0000400 --base $T1C --output $X > $V/export_i400_$r.log 2>&1 || stop "export of iteration 400 failed"
  fi
  log "1: trained -> $X"
done
# 2
PHASE=local SETS="ami ali en" VARS_Z="localk1" VARS_E="localk1" PORT0=25000 bash $SC/v22_p.sh > $V/local.log 2>&1 || stop "speech runs failed ($(tail -n 1 $V/local.log | cut -c1-200))"
log "2: localk1 done"
# 3
SETS="ami ali en" ROWS="LOC:__rllocalk1" bash $SC/v21_postproc.sh > $V/postproc_local.log 2>&1
$PY -m experiments.mist_w3po_v1.evaluation.v22_analysis --stage test --crf none --bon-en --local --out $A/v23_test.json > $V/analysis_test.log 2>&1 \
  && log "3: analysis written" || log "3: ANALYSIS FAILED ($(tail -n 1 $V/analysis_test.log | cut -c1-200))"
# 5
L=$V/pack_list_v23.txt
{ echo "# v23 local-only teacher outputs (2026-12-09)"
  for d in $SPD/*__rllocalk1*; do [ -d $d ] && echo "$d"; done; } > $L
LIST=$L DRY_RUN=0 PAR=4 bash scripts/storage/pack_dirs_to_s3.sh > $V/pack.log 2>&1; log "5: pack exit $?"
log "V23_RUN_DONE"
