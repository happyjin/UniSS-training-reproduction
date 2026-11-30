#!/usr/bin/env bash
# change 69: smoke test of hsc31 policies / masks on 6 edev items per job (card pool). Output eval_outputs/sst_hsmm_v1/v2smoke.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
D0=eval_outputs/sst_hsmm_v1
R=$D0/v2smoke
LOGD=logs/sst_hsmm_v1/v2smoke
export PIDS=$LOGD/jobs.pids
STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
VER=$D0/v/lora/a1.0000
TH=eval_outputs/mist_w3po_v1/wave17/merged_enc_wise05
ON=experiments.sst_hsmm_v1.hsc31_si_thinker
if [ -z "$DRY" ]; then
  for x in $R $LOGD; do [ -e $x ] && { echo "exists: $x" >&2; exit 1; }; done
  mkdir -p $LOGD $R/data
  for d in en2zh zh2en; do head -6 $D0/pfb0/dev/edev/data/items_${d}_0.jsonl > $R/data/items_$d.jsonl; done
  start_watcher
fi
ps_=(); g=0
for job in "la2 en2zh heal@0.75" "la3 zh2en heal@0.75" "la2cv en2zh heal@0.75" "holdk zh2en heal@2" "gate_sup en2zh heal@0.75" \
           "gate_joint zh2en heal@0.75" "oracle en2zh heal@0.75" "hsmm zh2en heal@0.75"; do
  read -r pol d spec <<< "$job"
  XF=""; [ $pol = hsmm ] && XF="--mask-cert sq --const-rel"
  ps_+=("$(launch $g ${pol}_$d "${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m $ON --mode hsc --variant n2 --samples 0 \
    --params $D0/h14/params.json --theta 0.75 --verifier $VER --second-view enh --views $D0/edev/views/$d --thinker $TH --direction $d \
    --gpu-mem 0.6 --variants $spec --policy $pol $XF --items-file $R/data/items_$d.jsonl --out $R/${pol}_$d)")
  g=$(( (g + 1) % 8 )); [ -n "$DRY" ] || sleep 10
done
waitp "${ps_[@]}"
touch $STOP
log "smoke done"
