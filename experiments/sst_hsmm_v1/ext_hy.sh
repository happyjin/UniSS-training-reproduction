#!/usr/bin/env bash
# change 70: Hy-SimulMT on the v2 test set (one pool card), then the two talker-pipeline tests p3v2hystd, p3v2hysc.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
DRY=${DRY_RUN:-}
LOGD=logs/sst_hsmm_v1/ext_hy
export PIDS=$LOGD/jobs.pids
STOP=$LOGD/watcher.stop
R=eval_outputs/sst_hsmm_v1/ext/hy
source experiments/sst_hsmm_v1/lib.sh
source experiments/sst_hsmm_v1/lib_pool.sh
[ -z "$DRY" ] && { [ -e $LOGD ] && { echo "exists $LOGD" >&2; exit 1; }; mkdir -p $LOGD; }
p=$(launch 0 hyjob env CUDA_VISIBLE_DEVICES=0 bash experiments/sst_hsmm_v1/ext_hy_job.sh)
waitp $p
[ -n "$DRY" ] && exit 0
for x in hy-std-w4 hy-sc-w4; do for d in en2zh zh2en; do [ -s $R/$x/blocks_${d}_w1.jsonl ] || die "hy blocks $x $d"; done; done
log "hy blocks done: $(grep -h DONE $R/run_*.log | tr '\n' ' ')"
bash experiments/sst_hsmm_v1/p3v2hystd_report.sh > logs/sst_hsmm_v1/p3v2hystd_report.log 2>&1 < /dev/null 8>&- 9>&- &
sleep 600
bash experiments/sst_hsmm_v1/p3v2hysc_report.sh > logs/sst_hsmm_v1/p3v2hysc_report.log 2>&1 < /dev/null 8>&- 9>&-
wait
log "hy tests done: $(ls eval_outputs/sst_hsmm_v1/p3v2hystd/DONE eval_outputs/sst_hsmm_v1/p3v2hysc/DONE 2>&1 | tr '\n' ' ')"
