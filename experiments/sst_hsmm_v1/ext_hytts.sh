#!/usr/bin/env bash
# change 70 amendment: Hy-SimulMT blocks -> Qwen3-TTS-0.6B-Base (its official SimulInfer speech back end), 4 workers stacked on
# cards with >= 25 GB free (eval only), then assemble + speech-only ASR + ext_score -> ext/hytts/<point>/<d>/per_item.jsonl.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
R=eval_outputs/sst_hsmm_v1/ext/hytts; LOGD=logs/sst_hsmm_v1/ext_hytts
PYT=/opt/dlami/nvme/jasonleeeli/venvs/tts_schemes/bin/python
PYE=/opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python; PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
log() { echo "$(TZ=Europe/Prague date '+%F %T %Z') $*"; }
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | awk -F', ' '$2 >= 25000 {print $1; exit}'; }
for x in $R $LOGD; do [ -e $x ] && { echo "exists $x" >&2; exit 1; }; done
mkdir -p $R $LOGD logs/baselines_hysimulmt_qwen3tts
PYTHONPATH=. $PYT experiments/sst_hsmm_v1/ext_hytts.py jobs > $LOGD/jobs.log 2>&1 || { log "jobs failed"; exit 1; }
log "jobs: $(tail -1 $LOGD/jobs.log)"
pids=()
for w in 0 1 2 3; do
  g=""; until [ -n "$g" ]; do g=$(pick); [ -n "$g" ] || sleep 30; done
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. setsid nohup $PYT experiments/baselines_hysimulmt_qwen3tts_v1/tts_worker.py $R/jobs.jsonl --reserve-gib 10 \
    > $LOGD/worker_$w.log 2>&1 < /dev/null 8>&- 9>&- &
  pids+=($!); log "worker $w card $g pid $!"; sleep 40
done
for p in "${pids[@]}"; do while kill -0 $p 2>/dev/null; do sleep 30; done; done
PYTHONPATH=. $PYT experiments/sst_hsmm_v1/ext_hytts.py assemble > $LOGD/assemble.log 2>&1 || { log "assemble failed"; exit 1; }
log "assembled: $(tr '\n' ' ' < $LOGD/assemble.log)"
for p in hy-std-w4 hy-sc-w4; do for d in en2zh zh2en; do
  O=$R/$p/$d
  $PYE reports/uniss_si_v4/speech_only.py $O > $LOGD/so_${p}_$d.log 2>&1 || { log "speech_only $p $d failed"; exit 1; }
  g=""; until [ -n "$g" ]; do g=$(pick); [ -n "$g" ] || sleep 30; done
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $O/results_speechonly.jsonl --output $O/asr_speech.jsonl \
    --device cuda:0 --batch-size 4 > $LOGD/asr_${p}_$d.log 2>&1 || { log "asr $p $d failed"; exit 1; }
  PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run $O --dir $d > $LOGD/score_${p}_$d.log 2>&1 || { log "score $p $d failed"; exit 1; }
  log "hytts $p $d: $(tail -1 $LOGD/score_${p}_$d.log)"
done; done
touch $R/DONE; log "hytts done"
