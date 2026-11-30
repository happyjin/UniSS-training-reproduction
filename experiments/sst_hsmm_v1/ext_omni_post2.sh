#!/usr/bin/env bash
# change 70 ext_omni post-processing, second part (ext_score now converts float WAV to PCM16): en2zh scoring, then zh2en in full.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
R=eval_outputs/sst_hsmm_v1/ext/omni; LOGD=logs/sst_hsmm_v1/ext_omni2
PYE=/opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python; PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run $R/run_en2zh --dir en2zh > $LOGD/score2_en2zh.log 2>&1 || { echo "score en2zh failed again"; exit 1; }
echo "$(TZ=Europe/Prague date '+%F %T %Z') omni en2zh: $(tail -1 $LOGD/score2_en2zh.log)"
d=zh2en
[ -e $R/run_$d ] && { echo "exists $R/run_$d"; exit 1; }
mkdir -p $R/run_$d
cat $R/cvss_$d/part_*.jsonl > $R/run_$d/results.jsonl
$PYE reports/uniss_si_v4/speech_only.py $R/run_$d > $LOGD/so_$d.log 2>&1 || { echo "speech_only $d failed"; exit 1; }
g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $R/run_$d/results_speechonly.jsonl --output $R/run_$d/asr_speech.jsonl \
  --device cuda:0 --batch-size 4 > $LOGD/asr_$d.log 2>&1 || { echo "asr $d failed"; exit 1; }
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run $R/run_$d --dir $d > $LOGD/score_$d.log 2>&1 || { echo "score $d failed"; exit 1; }
echo "$(TZ=Europe/Prague date '+%F %T %Z') omni $d: $(tail -1 $LOGD/score_$d.log)"
touch $R/DONE; echo "$(TZ=Europe/Prague date '+%F %T %Z') omni post done"
