#!/usr/bin/env bash
# change 70 ext_omni, second launch (the one-card engines hit OOM at start-up next to stacked eval jobs): the official split
# deploy config (thinker on the first visible card, talker + code2wav on the second), 2 shards x 2 pool cards, same output dir
# (qwen3omni_native_cvss.py appends to its part files and skips finished ids).
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
O=eval_outputs/sst_hsmm_v1/ext/omni
LOGD=logs/sst_hsmm_v1/ext_omni2
export PIDS=$LOGD/jobs.pids
STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
[ -z "$DRY" ] && { [ -e $LOGD ] && { echo "exists $LOGD" >&2; exit 1; }; mkdir -p $LOGD; }
W='import sys; from pathlib import Path; import experiments.s2st_baselines_v1.qwen3omni_native_cvss as M; M.ITEMS = Path("eval_outputs/mist_w3po_v1/test_robust/UE_abs/data/items_{d}.jsonl").resolve(); M.main()'
ps_=()
for k in 0 1; do
  ps_+=("$(launch 0,1 omni_$k "${VENV[@]}" CUDA_VISIBLE_DEVICES=0,1 $PYV -c "$W" --out $O --shard $k --num-shards 2 \
    --deploy-config experiments/s2st_baselines_v1/qwen3omni_native_split.yaml)")
  [ -n "$DRY" ] || sleep 90
done
waitp "${ps_[@]}"
[ -n "$DRY" ] || log "omni offline done: $(cat $O/cvss_*/part_*.jsonl 2>/dev/null | wc -l) rows"
