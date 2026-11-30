#!/usr/bin/env bash
# change 70 ext_seam post-processing (fix: the runner's rows carry repo-relative paths, which speech_only.py joins with the run dir):
# run_<d>/results.jsonl = the merged rows with absolute paths, then speech-only ASR, ext_score, and ext/seam/DONE.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
R=eval_outputs/sst_hsmm_v1/ext/seam; LOGD=logs/sst_hsmm_v1/ext_seam
PYE=/opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python; PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
for d in en2zh zh2en; do
  [ -e $R/run_$d ] && { echo "exists $R/run_$d"; exit 1; }
  mkdir -p $R/run_$d
  $PYQ -I - $R/$d $R/run_$d/results.jsonl <<'PY' || exit 1
import glob, json, os, sys
root = os.getcwd()
rows = [json.loads(l) for f in sorted(glob.glob(f"{sys.argv[1]}/part_*.jsonl")) for l in open(f, encoding="utf-8") if l.strip()]
with open(sys.argv[2], "x", encoding="utf-8") as fh:
    for r in rows:
        for k in ("audio_path", "speech_path", "source_audio_path"):
            if r.get(k) and not os.path.isabs(r[k]):
                r[k] = os.path.join(root, r[k])
        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(rows))
PY
  $PYE reports/uniss_si_v4/speech_only.py $R/run_$d > $LOGD/so2_$d.log 2>&1 || { echo "speech_only $d failed"; exit 1; }
  g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $R/run_$d/results_speechonly.jsonl --output $R/run_$d/asr_speech.jsonl \
    --device cuda:0 --batch-size 4 > $LOGD/asr2_$d.log 2>&1 || { echo "asr $d failed"; exit 1; }
  PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run $R/run_$d --dir $d > $LOGD/score_$d.log 2>&1 || { echo "score $d failed"; exit 1; }
  echo "$(TZ=Europe/Prague date '+%F %T %Z') seam $d scored: $(tail -1 $LOGD/score_$d.log)"
done
touch $R/DONE
echo "$(TZ=Europe/Prague date '+%F %T %Z') seamless runs + ASR done (post)"
