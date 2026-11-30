#!/usr/bin/env bash
# change 70 ext_omni: Qwen3-Omni-30B-A3B-Instruct native offline S2ST (experiments/s2st_baselines_v1/qwen3omni_native_cvss.py
# unchanged, its ITEMS pointed at the v2 test items) on 2 pool cards (one-card deploy config), 2 shards.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
O=eval_outputs/sst_hsmm_v1/ext/omni
LOGD=logs/sst_hsmm_v1/ext_omni
export PIDS=$LOGD/jobs.pids
STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
[ -z "$DRY" ] && { for x in $O $LOGD; do [ -e $x ] && { echo "exists $x" >&2; exit 1; }; done; mkdir -p $O $LOGD; }
W='import sys; from pathlib import Path; import experiments.s2st_baselines_v1.qwen3omni_native_cvss as M; M.ITEMS = Path("eval_outputs/mist_w3po_v1/test_robust/UE_abs/data/items_{d}.jsonl").resolve(); M.main()'
ps_=()
for k in 0 1; do
  ps_+=("$(launch $k omni_$k "${VENV[@]}" CUDA_VISIBLE_DEVICES=$k $PYV -c "$W" --out $O --shard $k --num-shards 2 \
    --deploy-config experiments/s2st_baselines_v1/qwen3omni_native_onecard.yaml)")
  [ -n "$DRY" ] || sleep 60
done
waitp "${ps_[@]}"
[ -n "$DRY" ] || log "omni offline done: $(ls $O)"
