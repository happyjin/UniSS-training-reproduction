#!/usr/bin/env bash
# change 69-A: counterfactual finals (cf_decode) on the h1 rollouts (8 jobs) and on the pfb0 dev runs of ASC theta 0.75 (12 jobs, P1
# on-policy calibration), card pool; then (CPU) v2fit build with cf labels, audit, anchored HSMM on Y^cf (m_cf), test script and
# pf_pipe2 TAG=v2cf (dev grid of pfb0, pf_analyze, test).  Refuses existing outputs.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
D0=eval_outputs/sst_hsmm_v1
R=$D0/v2fit/cf
LOGD=logs/sst_hsmm_v1/v2cf_dec
export PIDS=$LOGD/jobs.pids
STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
if [ -z "$DRY" ]; then
  for x in $R $LOGD $D0/v2fit/m_cf $D0/v2cf; do [ -e $x ] && { echo "exists: $x" >&2; exit 1; }; done
  mkdir -p $LOGD $R; git rev-parse HEAD > $R/commit.txt
  start_watcher
fi
ps_=(); g=0
for d in en2zh zh2en; do for k in 0 1 2 3; do
  ps_+=("$(launch $g h1_${d}_$k "${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.cf_decode \
    --blocks $D0/h1/roll_${d}_$k/blocks_${d}_w1.jsonl --items $D0/h1/run/data/items_${d}_$k.jsonl --direction $d --out $R/h1_${d}_$k.jsonl)")
  g=$(( (g + 1) % 8 )); [ -n "$DRY" ] || sleep 15
done; done
for ds in edev cvdev; do for d in en2zh zh2en; do
  sp=heal_0.75; [ $d = zh2en ] && sp=base_0.75
  for k in 0 1 2; do
    ps_+=("$(launch $g dev_${ds}_${d}_$k "${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.cf_decode \
      --blocks $D0/pfb0/dev/$ds/run_${d}_$k/blocks_${d}_$sp.jsonl --items $D0/pfb0/dev/$ds/data/items_${d}_$k.jsonl --direction $d --out $R/dev_${ds}_${d}_$k.jsonl)")
    g=$(( (g + 1) % 8 )); [ -n "$DRY" ] || sleep 15
  done
done; done
waitp "${ps_[@]}"
[ -n "$DRY" ] && exit 0
touch $STOP
for d in en2zh zh2en; do for k in 0 1 2 3; do [ -s $R/h1_${d}_$k.jsonl ] || die "cf h1 $d $k"; done; done
log "cf decodes done: $(cat $R/*.jsonl | wc -l) rows"
OMP_NUM_THREADS=8 PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit build --cf "$R/h1_*.jsonl" --out $D0/v2fit/seqs_cf.pkl > $LOGD/build.log 2>&1 || die "build"
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit audit --cache $D0/v2fit/seqs_cf.pkl --out $D0/v2fit/cf_audit.json > $LOGD/audit.log 2>&1 || die "audit"
OMP_NUM_THREADS=16 PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2fit fit --cache $D0/v2fit/seqs_cf.pkl --kind hsmm --labels cf --out-dir $D0/v2fit/m_cf > $LOGD/fit_cf.log 2>&1 || die "fit cf"
log "m_cf fitted: $(grep heldout $LOGD/fit_cf.log | cut -c1-200)"
(cd experiments/sst_hsmm_v1 && bash make_pf_report.sh v2cf experiments.sst_hsmm_v1.hsc31_si_thinker $D0/v2fit/m_cf/params.json "" eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05 > /dev/null) || die "mk report"
TAG=v2cf ONLINE=experiments.sst_hsmm_v1.hsc31_si_thinker PRM=$D0/v2fit/m_cf/params.json GRID="0.85 0.80 0.75 0.70 0.65 0.60" \
  bash experiments/sst_hsmm_v1/pf_pipe2.sh > logs/sst_hsmm_v1/v2cf.log 2>&1 < /dev/null 8>&- 9>&-
log "v2cf pipeline rc=$?"
