#!/usr/bin/env bash
# change 70 ext_seam: SeamlessStreaming (official agent, official defaults) on the v2 test items, 6 shards per direction stacked on
# cards with >= 30 GB free (eval only, ~12 GB each), then merge + speech-only ASR + dip player. Refuses existing outputs.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
R=eval_outputs/sst_hsmm_v1/ext/seam; LOGD=logs/sst_hsmm_v1/ext_seam
PYS=/opt/dlami/nvme/jasonleeeli/venvs/s2st_baselines/bin/python
PYE=/opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python
PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
export SSL_CERT_FILE=/opt/dlami/nvme/jasonleeeli/venvs/s2st_baselines/lib/python3.11/site-packages/certifi/cacert.pem  # conda python3.11 lacks CA certs
log() { echo "$(TZ=Europe/Prague date '+%F %T %Z') $*"; }
for d in en2zh zh2en; do [ -e $R/$d ] && { echo "exists $R/$d" >&2; exit 1; }; done
mkdir -p $LOGD
pick() {   # the card with the most free memory (needs >= 30 GB)
  nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | awk -F', ' '$2 >= 30000 {print $1; exit}'
}
pids=()
for d in en2zh zh2en; do for k in 0 1 2 3 4 5; do
  g=""; until [ -n "$g" ]; do g=$(pick); [ -n "$g" ] || sleep 30; done
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. setsid nohup $PYS experiments/s2st_baselines_v1/seamless/run_seamless.py --direction $d \
    --items $R/items_$d.jsonl --out $R/$d --shard $k --num-shards 6 > $LOGD/run_${d}_$k.log 2>&1 < /dev/null 8>&- 9>&- &
  pids+=($!); log "seamless $d shard $k card $g pid $!"; sleep 45
done; done
for p in "${pids[@]}"; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
for d in en2zh zh2en; do
  n=$(cat $R/$d/part_*.jsonl | wc -l); log "$d rows $n"
  cat $R/$d/part_*.jsonl > $R/$d/results.jsonl
  $PYE reports/uniss_si_v4/speech_only.py $R/$d > $LOGD/so_$d.log 2>&1 || { log "speech_only $d failed"; exit 1; }
  g=""; until [ -n "$g" ]; do g=$(pick); [ -n "$g" ] || sleep 30; done
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $R/$d/results_speechonly.jsonl --output $R/$d/asr_speech.jsonl \
    --device cuda:0 --batch-size 4 > $LOGD/asr_$d.log 2>&1 || { log "asr $d failed"; exit 1; }
done
log "seamless runs + ASR done"
touch $R/DONE
