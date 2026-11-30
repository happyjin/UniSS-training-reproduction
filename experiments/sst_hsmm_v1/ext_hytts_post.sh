#!/usr/bin/env bash
# change 70 amendment, Hy + Qwen3-TTS post-processing fix: the assembled rows lacked src_lang / tgt_lang (needed by the ASR step).
# results.jsonl -> results.jsonl.nolang (kept), new results.jsonl with the language fields; then speech_only, ASR, ext_score.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
R=eval_outputs/sst_hsmm_v1/ext/hytts; LOGD=logs/sst_hsmm_v1/ext_hytts
PYE=/opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python; PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
log() { echo "$(TZ=Europe/Prague date '+%F %T %Z') $*"; }
pick() { nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | awk -F', ' '$2 >= 25000 {print $1; exit}'; }
for p in hy-std-w4 hy-sc-w4; do for d in en2zh zh2en; do
  O=$R/$p/$d
  [ -e $O/results.jsonl.nolang ] && { log "exists $O/results.jsonl.nolang"; exit 1; }
  command mv -n $O/results.jsonl $O/results.jsonl.nolang
  [ -e $O/results_speechonly.jsonl ] && command mv -n $O/results_speechonly.jsonl $O/results_speechonly.jsonl.nolang
  $PYQ -I - $O/results.jsonl.nolang $O/results.jsonl $d <<'PY' || exit 1
import json, sys
src, tgt = {"en2zh": ("eng", "cmn"), "zh2en": ("cmn", "eng")}[sys.argv[3]]
with open(sys.argv[2], "x", encoding="utf-8") as fh:
    for l in open(sys.argv[1], encoding="utf-8"):
        r = json.loads(l); r.update(src_lang=src, tgt_lang=tgt); fh.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
  $PYE reports/uniss_si_v4/speech_only.py $O > $LOGD/so_${p}_$d.log 2>&1 || { log "speech_only $p $d failed"; exit 1; }
  g=""; until [ -n "$g" ]; do g=$(pick); [ -n "$g" ] || sleep 30; done
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $O/results_speechonly.jsonl --output $O/asr_speech.jsonl \
    --device cuda:0 --batch-size 4 > $LOGD/asr2_${p}_$d.log 2>&1 || { log "asr $p $d failed"; exit 1; }
  PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run $O --dir $d > $LOGD/score_${p}_$d.log 2>&1 || { log "score $p $d failed"; exit 1; }
  log "hytts $p $d: $(tail -1 $LOGD/score_${p}_$d.log)"
done; done
touch $R/DONE; log "hytts done"
