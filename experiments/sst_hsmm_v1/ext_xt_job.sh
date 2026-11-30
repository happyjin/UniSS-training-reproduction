#!/usr/bin/env bash
# change 70 ext_xt (inside one pool job, card = CUDA_VISIBLE_DEVICES): X-Translator's services (start_servers.sh, released settings),
# the xt-default point on the v2 test items for both directions (run_point.sh, 4 driver shards, simulated source clock), then the
# services are stopped by their PID files.
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
E=experiments/baselines_xtranslator_v1; O=eval_outputs/sst_hsmm_v1/ext/xt; SD=eval_outputs/baselines_xtranslator_v1/servers/v2xt
CARD=$CUDA_VISIBLE_DEVICES
TAG=v2xt CARD=$CARD MT=1 MT_PORT=18150 NASR=4 ASR_BASE=18051 NTTS=4 TTS_BASE=18251 bash $E/start_servers.sh || exit 1
for i in $(seq 1 60); do curl -sf http://127.0.0.1:18150/v1/models > /dev/null && break; sleep 10; done
sleep 180
rc=0
for d in en2zh zh2en; do
  POINT=xt-default DIR=$d CARD=$CARD NSH=4 ASR_BASE=18051 TTS_BASE=18251 MT_PORT=18150 ITEMS=$(pwd)/$O/items_$d.jsonl OUTROOT=$(pwd)/$O \
    bash $E/run_point.sh || rc=1
  for f in $O/xt-default/realsi_$d/logs/driver_shard*.pid; do p=$(cat $f); while kill -0 $p 2>/dev/null; do sleep 20; done; done
  echo "$(date) $d drivers done: $(cat $O/xt-default/realsi_$d/part_*.jsonl 2>/dev/null | wc -l) rows"
done
for f in $SD/*.pid; do p=$(cat $f); kids=$(ps -o pid= --ppid $p); kill $p $kids 2>/dev/null; done
sleep 30
exit $rc
