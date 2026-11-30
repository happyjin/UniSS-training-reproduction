#!/usr/bin/env bash
# change 69-D: compute replay (rt_bench) of v2la2 (la2), v2lacv (la2cv), p3hk (asc), both directions, 6 pool jobs; plus a talker timing
# job per direction: the U1T3 talker (as p3hk) run on ONE item at a time for the first 10 subset items of p3hk (timing line of
# si_infer: talker / decode seconds per item, blocks per item). Waits for p3v2la2/DONE and p3v2lacv/DONE. Refuses existing outputs.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
D0=eval_outputs/sst_hsmm_v1
R=$D0/v2rt
LOGD=logs/sst_hsmm_v1/v2rt
export PIDS=$LOGD/jobs.pids
STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
T=eval_outputs/mist_w3po_v1/test_robust
TALKER=eval_outputs/uniss_qwen3_omni_v1/si_t1c_20261021T181440Z/autoext/export_1500/uniss
if [ -z "$DRY" ]; then
  for x in $R $LOGD; do [ -e $x ] && { echo "exists: $x" >&2; exit 1; }; done
  mkdir -p $LOGD $R/talk
  until [ -e $D0/p3v2la2/DONE ] && [ -e $D0/p3v2lacv/DONE ]; do
    for x in p3v2la2 p3v2lacv; do [ -e $D0/$x/FAILED ] && { log "$x failed"; exit 1; }; done; sleep 60; done
  git rev-parse HEAD > $R/commit.txt
  start_watcher
fi
ps_=(); g=0
for d in en2zh zh2en; do
  for x in "v2la2 la2" "v2lacv la2cv" "p3hk asc"; do
    read -r root pol <<< "$x"; [ $root = p3hk ] || root=p3$root
    ps_+=("$(launch $g rt_${pol}_$d "${VENV[@]}" CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.sst_hsmm_v1.rt_bench --root $root --policy $pol --direction $d --out $R/rt_${pol}_$d.jsonl)")
    g=$(( (g + 1) % 8 )); [ -n "$DRY" ] || sleep 20
  done
  # talker: one item per run, 10 items
  ps_+=("$(launch $g talk_$d bash -c "set -e; cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
    ids=\$(PYTHONPATH=. $PYQ -c 'import sys; sys.path.insert(0, \".\"); from experiments.sst_hsmm_v1.rt_bench import subset; print(\" \".join(subset(\"$d\")[:5] + subset(\"$d\")[100:105]))')
    for i in \$ids; do
      mkdir -p $R/talk/$d/\$i
      grep -F \"\\\"id\\\": \\\"\$i\\\"\" $T/UE_abs/data/items_$d.jsonl > $R/talk/$d/\$i/items.jsonl
      grep -F \"\\\"id\\\": \\\"\$i\\\"\" $D0/p3hk/thinker_$d/blocks_${d}_w1.jsonl > $R/talk/$d/\$i/blocks.jsonl
      ${VENV[*]} SI_KV_CACHE_GIB=7.73 CUDA_VISIBLE_DEVICES=$g $PYV -m experiments.mist_w3po_v1.voicecond.idea1_si_infer_vo \
        --voice-override $D0/p3hk/tokens/tokens_new_$d.jsonl --model $TALKER --window 1 --text-policy file --speed-policy queue \
        --queue-shift-per-s 0 --speed-shift 1 --final-shift 3 --gpu-mem 0.1 --seed 20261021 --direction $d --output $R/talk/$d/\$i/out \
        --shard 0 --num-shards 1 --blocks-file $R/talk/$d/\$i/blocks.jsonl --items-file $R/talk/$d/\$i/items.jsonl > $R/talk/$d/\$i/log.txt 2>&1
    done")")
  g=$(( (g + 1) % 8 ))
done
waitp "${ps_[@]}"
[ -n "$DRY" ] && exit 0
touch $STOP
log "rt done"
