#!/usr/bin/env bash
# v21 budget sweep (prereg reports/mist_w3po_v1/v21_budget_sweep_prereg.zh-CN.md): for each latency budget
# (A' rule path - DROP seconds, DROP in DROPS), train the PA Talker of both directions on the CRF posterior of that
# budget (run_talker_crf.sh, the settings of the paper's Talkers: T1c, 1200 steps, 4 cards; En->Zh exported at
# iteration 400 as the paper's), then speak B's read-merged text with it (v21_budget_orch.py, variant plemk1: one sample,
# the Talker's own rate, no selection), two TTS seeds, and compute the chunk-protocol latency (v11_p01_factorial.sh's
# lat(), verbatim). Rows: eval_outputs/mist_w3po_v1/talker_crf/rows_budget/plem_<dir>_d<tag>.pt (talker_rows --drop).
#   PHASE=train|eval DROPS="0.1 0.5 0.7" [SETS="devz deve ami ali en"] [DRY_RUN=1] bash v21_budget_sweep.sh
# train: per DROP, Zh->En and En->Zh at the same time on TRAIN_CARDS (default 0,1,2,3); waits until the check-2 runs
#        are over and each of those cards has >= 60 GiB free. eval: every DROP x set chain at once, 90 s apart (the orchestrators place the jobs).
# Refuses to overwrite: an existing training log / export / run dir / marker stops that item.
# Run detached: setsid nohup bash ... > logs/mist_w3po_v1/v21_budget/<phase>.log 2>&1 < /dev/null 9>&- &
# Checked with bash -n and DRY_RUN=1 only.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
. experiments/mist_w3po_v1/scripts/joint_lib.sh
export PATH=$J/venvs/vllm_omni_030/bin:$PATH
PHASE=${PHASE:?train|eval}
DROPS=${DROPS:?}
SETS=${SETS:-"devz deve ami ali en"}
PORT0=${PORT0:-21000}
BL=logs/mist_w3po_v1/v21_budget
RB=eval_outputs/mist_w3po_v1/talker_crf/rows_budget
TC=eval_outputs/mist_w3po_v1/talker_crf
T1C=$PWD/eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss
RT1=joint_v8h6k_20261113T073658Z_s06000
FORCH="$PY $SC/v21_budget_orch.py"
tag() { echo "$1" | tr -d .; }
rid() { echo "talker_plem_$1_b$(tag $2)_v21"; }                    # <dir> <drop>
exp_of() { local r; r=$(rid $1 $2); [ $1 = en2zh ] && echo $TC/$r/export_i0400 || echo $TC/$r/export; }
flag() { ( set -o noclobber; echo "$(date -u +%FT%TZ) $*" > $BL/FAILED_${PHASE}_$(date -u +%s%N) ); log "V21B_STOP: $*"; }
TRAIN_CARDS=${TRAIN_CARDS:-0,1,2,3}   # 2026-12-03 22:20 UTC: another session (qabc_v19) holds cards 3-7 with small workers; both directions train on 0-3
cards_idle() {   # every training card has >= 60 GiB free (v21_night.sh waits for the check-2 runs before this)
  local c
  for c in $(echo $TRAIN_CARDS | tr ',' ' '); do
    [ "$(nvidia-smi -i $c --query-gpu=memory.used --format=csv,noheader,nounits)" -le $((143771 - 61440)) ] || return 1
  done
}

train_one() {   # <dir> <drop> <cards> <port>
  local d=$1 dr=$2 cards=$3 port=$4 r rows tl
  r=$(rid $d $dr); rows=$RB/plem_${d}_d$(tag $dr).pt; tl=$BL/train_$r.log
  if [ -n "${DRY_RUN:-}" ]; then
    echo "train $r rows $rows cards $cards"; [ -s $rows ] && echo "  rows ok: $(tr -d '\n ' < $rows.json | cut -c1-200)" || echo "  ROWS MISSING"
    DRY_RUN=1 RUN_ID=$r MODE=plem ROWS=$rows CARDS=$cards MASTER_PORT=$port OMP_NUM_THREADS=16 bash $SC/run_talker_crf.sh | tail -1; return 0
  fi
  [ -s $rows ] || { flag "no rows $rows"; return 1; }
  [ -e $tl ] && { flag "$tl exists (not overwritten)"; return 1; }
  RUN_ID=$r MODE=plem ROWS=$rows CARDS=$cards MASTER_PORT=$port OMP_NUM_THREADS=16 bash $SC/run_talker_crf.sh > $tl 2>&1 < /dev/null
  grep -q TALKER_CRF_DONE $tl || { flag "training $r: $(grep -E 'TALKER_CRF_' $tl | tail -1) $(tail -1 $tl | cut -c1-200)"; return 1; }
  if [ $d = en2zh ]; then
    CUDA_VISIBLE_DEVICES="" $PY experiments/uniss_qwen3_omni_v1/training/export_e2.py \
      --checkpoint-dir checkpoints/mist_w3po_v1/$r/iter_0000400 --base $T1C --output $TC/$r/export_i0400 \
      > $BL/export_i400_$r.log 2>&1 || { flag "export of iteration 400 failed: $r"; return 1; }
  fi
  log "trained $r -> $(exp_of $d $dr)"
}

setvars() {   # as v11_p01_factorial.sh
  case $1 in
    devz) N=jdev_bz_$RT1;   D=zh2en; K=dev;  WIN=$WZ_DEV; CW=$WZ_DEVC; REF="";      DR="";    SP=dev;;
    deve) N=jdev_be_$RT1;   D=en2zh; K=dev;  WIN=$WE_DEV; CW=$WE_DEVC; REF=$RE_DEV;  DR="";    SP=dev;;
    ami)  N=jtest_bami_$RT1; D=zh2en; K=test; WIN=$WT_AMI; CW=$WT_AMIC; REF=$RT_AMI; DR=zh2en; SP=test;;
    ali)  N=jtest_bali_$RT1; D=zh2en; K=ali;  WIN=$WT_ALI; CW=$WT_ALIC; REF=$RT_ALI; DR=ali;   SP=test;;
    en)   N=jtest_ben_$RT1;  D=en2zh; K=test; WIN=$WT_EN;  CW=$WT_ENC;  REF=$RE_TEST; DR="";   SP=test;;
    *) echo "bad set $1"; exit 1;;
  esac
}
lat() {   # <set> <speech run name>: v11_p01_factorial.sh's lat(), verbatim
  local s=$1 n=$2 O f
  setvars $s
  O=$TE/${n%_tts2}; mkdir -p $O; f=$O/lat_chunk_$n.json
  [ -s $f ] && return 0
  if [ $D = zh2en ] && [ $SP = dev ]; then
    CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.speech_latency_lit --run $DEC/$n --talker $SPD/$n/talker \
      --win $CW --out $f > $f.log 2>&1 || log "chunk LAAL failed: $n"
  elif [ $D = zh2en ]; then
    CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.on_refset --ref-win $REF --dr $DR \
      experiments.mist_w3po_v1.evaluation.speech_latency_lit --run $DEC/$n --talker $SPD/$n/talker --win $CW --out $f > $f.log 2>&1 || log "chunk LAAL failed: $n"
  else
    CUDA_VISIBLE_DEVICES= $PY -m experiments.mist_w3po_v1.evaluation.en2zh_lat --ref-win $REF --work $f.work --run $DEC/$n \
      --talker $SPD/$n/talker --win $CW --out $f > $f.log 2>&1 || log "chunk LAAL failed: $n"
  fi
}
chain() {   # <set> <drop> <port0>
  local s=$1 dr=$2 p=$3 t x
  setvars $s
  t=$(tag $dr); x=$(exp_of $D $dr)
  local R=$BL/eval/$s/b$t nm=${N}__rlplemk1b$t
  local C="$FORCH --variant plemk1 --plem-export $x --dir $D --set $K --base $JO/joint_v8h6k_20261113T073658Z/merged_s06000/thinker_merged --run $R --name $nm --ckpt - --speech-from ${N}_rl --window 1 --cap135 --scorer-port0 $p"
  if [ -n "${DRY_RUN:-}" ]; then
    echo "$s/b$t: $C"; [ -e $x/uniss/model.safetensors ] && $C --dry 2>&1 | tail -1 || echo "  EXPORT MISSING: $x"; return 0
  fi
  [ -e $x/uniss/model.safetensors ] || { flag "$nm: no export $x"; return 1; }
  [ -e $R ] && { flag "$R exists (not overwritten)"; return 1; }
  mkdir -p $BL/eval/$s
  setsid nohup $C < /dev/null > $R.launch.log 2>&1 9>&- &
  log "$nm orchestrator pid $!"
  wait_done $R; [ -z "$(orch_failed $R)" ] || { flag "$nm failed ($(tail -1 $R/orch.log | cut -c1-200))"; return 1; }
  for y in $nm ${nm}_tts2; do lat $s $y; done
  log "$nm done"
}

mkdir -p $BL
DONE_M=$BL/DONE_$PHASE
if [ -z "${DRY_RUN:-}" ] && [ -e $DONE_M ]; then log "拒绝覆盖已有输出: $DONE_M"; exit 1; fi
log "V21B $PHASE: drops [$DROPS] sets [$SETS]"
if [ $PHASE = train ]; then
  k=0
  for dr in $DROPS; do
    if [ -z "${DRY_RUN:-}" ]; then until cards_idle; do sleep 60; done; log "cards idle; training drop $dr"; fi
    ( train_one zh2en $dr $TRAIN_CARDS $((29911 + 2 * k)) ) & a=$!
    [ -z "${DRY_RUN:-}" ] && sleep 60
    ( train_one en2zh $dr $TRAIN_CARDS $((29912 + 2 * k)) ) & b=$!
    wait $a; wait $b; k=$((k + 1))
  done
else
  export ORCH_TALK_PAIR_GAP_S=20 ORCH_LEDGER_VLLM_GAP_S=20
  PIDS=""; k=0
  for dr in $DROPS; do
    for s in $SETS; do
      if [ -n "${DRY_RUN:-}" ]; then chain $s $dr $((PORT0 + 10 * k)); k=$((k + 1)); continue; fi
      ( chain $s $dr $((PORT0 + 10 * k)) ) &
      PIDS="$PIDS $!"; k=$((k + 1))
      sleep 90
    done
  done
  [ -n "${DRY_RUN:-}" ] && exit 0
  for p in $PIDS; do wait $p; done
fi
[ -n "${DRY_RUN:-}" ] && exit 0
ls $BL/FAILED_${PHASE}_* > /dev/null 2>&1 && { log "V21B_STOP: a step failed ($(cat $BL/FAILED_${PHASE}_* | tr '\n' ' ' | cut -c1-300))"; exit 1; }
( set -o noclobber; echo "utc $(date -u +%FT%TZ)" > $DONE_M ) || log "marker exists"
log "V21B_${PHASE}_DONE"
