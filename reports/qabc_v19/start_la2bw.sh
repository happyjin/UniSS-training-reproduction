#!/usr/bin/env bash
# Start the v19 adapted-LA2 speech control, detached: talker workers 75 s apart, then ASR workers.
#   bash reports/qabc_v19/start_la2bw.sh "<talker cards, repeats allowed>" "<asr cards>"      (DRY_RUN=1 prints only)
set -u
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
T=reports/qabc_v19/la2bw_tasks_b.jsonl
ENV="PATH=/opt/dlami/nvme/jasonleeeli/venvs/vllm_omni_030/bin:$PATH VLLM_USE_FLASHINFER_SAMPLER=0 VLLM_CACHE_ROOT=/opt/dlami/nvme/jasonleeeli/cache/vllm_omni_030 PYTHONPATH=. PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8"
PYV=/opt/dlami/nvme/jasonleeeli/venvs/vllm_omni_030/bin/python
i=0
for c in $1; do
  i=$((i+1)); L=logs/qabc_v19/talker_b_w${i}_c${c}.log
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "talker card $c -> $L"; continue; fi
  [ $i = 1 ] || sleep 75
  env $ENV CUDA_VISIBLE_DEVICES=$c setsid nohup $PYV -u reports/qabc_v19/talker_worker_shm.py talker $T --gpu-mem 0.10 > "$L" 2>&1 < /dev/null &
  echo "[$(date -u '+%F %T')] talker w$i card $c pid $!"
done
for c in $2; do
  L=logs/qabc_v19/asr_b_c${c}.log
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "asr card $c -> $L"; continue; fi
  env $ENV CUDA_VISIBLE_DEVICES=$c setsid nohup $PYV -u reports/qabc_v19/talker_worker_shm.py asr $T > "$L" 2>&1 < /dev/null &
  echo "[$(date -u '+%F %T')] asr card $c pid $!"
done
