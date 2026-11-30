#!/usr/bin/env bash
# change 70 ext_xt: items, then (after ext/seam/DONE) one pool job ext_xt_job.sh, then merge + speech-only ASR + ext_score.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
O=eval_outputs/sst_hsmm_v1/ext/xt; LOGD=logs/sst_hsmm_v1/ext_xt
export PIDS=$LOGD/jobs.pids; STOP=$LOGD/watcher.stop
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
if [ -z "$DRY" ]; then
  for x in $O $LOGD; do [ -e $x ] && { echo "exists $x" >&2; exit 1; }; done
  mkdir -p $O $LOGD
  $PYQ -I - <<'PY' || die "items"
import json
for d in ("en2zh", "zh2en"):
    with open(f"eval_outputs/sst_hsmm_v1/ext/xt/items_{d}.jsonl", "x", encoding="utf-8") as fh:
        for l in open(f"eval_outputs/mist_w3po_v1/test_robust/UE_abs/data/items_{d}.jsonl", encoding="utf-8"):
            r = json.loads(l)
            fh.write(json.dumps({"id": r["id"], "wav": r["audio"], "start": 0, "end": int(r["dur_ms"]), "src_text": r.get("src_text", ""),
                                 "trg_text": r["translation"]}, ensure_ascii=False) + "\n")
PY
  until [ -e eval_outputs/sst_hsmm_v1/ext/seam/DONE ]; do sleep 60; done
fi
p=$(launch 0 xtjob env CUDA_VISIBLE_DEVICES=0 bash experiments/sst_hsmm_v1/ext_xt_job.sh)
waitp $p
[ -n "$DRY" ] && exit 0
for d in en2zh zh2en; do
  mkdir -p $O/$d
  cat $O/xt-default/realsi_$d/part_*.jsonl > $O/$d/results.jsonl
  $PYE reports/uniss_si_v4/speech_only.py $O/$d > $LOGD/so_$d.log 2>&1 || die "speech_only $d"
  g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
  CUDA_VISIBLE_DEVICES=$g PYTHONPATH=. $PYE -m evaluation.asr_transcribe --input $O/$d/results_speechonly.jsonl --output $O/$d/asr_speech.jsonl \
    --device cuda:0 --batch-size 4 > $LOGD/asr_$d.log 2>&1 || die "asr $d"
  PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.ext_score --run $O/$d --dir $d > $LOGD/score_$d.log 2>&1 || die "score $d"
done
touch $O/DONE; log "xt done"
