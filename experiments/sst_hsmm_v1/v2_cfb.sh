#!/usr/bin/env bash
# change 69 addendum 3: cf_decode --before on the pfb0 dev runs of ASC theta 0.75 (12 pool jobs) -> eval_outputs/sst_hsmm_v1/v2fit/cfb
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
D0=eval_outputs/sst_hsmm_v1; R=$D0/v2fit/cfb; LOGD=logs/sst_hsmm_v1/v2cfb
export PIDS=$LOGD/jobs.pids; STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
if [ -z "$DRY" ]; then for x in $R $LOGD; do [ -e $x ] && { echo "exists: $x" >&2; exit 1; }; done; mkdir -p $LOGD $R; start_watcher; fi
ps_=(); g=0
for ds in edev cvdev; do for d in en2zh zh2en; do
  sp=heal_0.75; [ $d = zh2en ] && sp=base_0.75
  for k in 0 1 2; do
    ps_+=("$(launch $g b_${ds}_${d}_$k "${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.cf_decode --before \
      --blocks $D0/pfb0/dev/$ds/run_${d}_$k/blocks_${d}_$sp.jsonl --items $D0/pfb0/dev/$ds/data/items_${d}_$k.jsonl --direction $d --out $R/dev_${ds}_${d}_$k.jsonl)")
    g=$(( (g + 1) % 8 )); [ -n "$DRY" ] || sleep 15
  done
done; done
waitp "${ps_[@]}"
[ -n "$DRY" ] || { touch $STOP; log "cfb done"; }
