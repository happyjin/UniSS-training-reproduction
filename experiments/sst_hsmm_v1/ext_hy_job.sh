#!/usr/bin/env bash
# change 70: inside one pool job (its card = CUDA_VISIBLE_DEVICES): Hy-SimulMT vLLM server (serve_hy.sh, UTIL 0.7), then ext_hy.py for
# hy-std-w4 and hy-sc-w4 in both directions (concurrency 48), then stop the server by PID (and its children).
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
O=eval_outputs/sst_hsmm_v1/ext/hy; PORT=18816
mkdir -p $O
GPU=$CUDA_VISIBLE_DEVICES PORT=$PORT UTIL=0.7 setsid bash experiments/baselines_hysimulmt_v1/serve_hy.sh > $O/server.log 2>&1 < /dev/null &
SP=$!
for i in $(seq 1 120); do curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null && break; sleep 10; done
curl -sf http://127.0.0.1:$PORT/v1/models > /dev/null || { echo "server not up"; kill $SP; exit 1; }
rc=0
for p in hy-std-w4 hy-sc-w4; do for d in en2zh zh2en; do
  /opt/dlami/nvme/jasonleeeli/venvs/hysimulmt/bin/python experiments/sst_hsmm_v1/ext_hy.py --direction $d --point $p \
    --url http://127.0.0.1:$PORT/v1 --out $O/$p > $O/run_${p}_$d.log 2>&1 || { echo "ext_hy $p $d rc=$?"; rc=1; }
done; done
kids=$(ps -o pid= --ppid $SP); kill $SP 2>/dev/null; sleep 15
for k in $kids $(ps -eo pid=,ppid= | awk -v s=$SP '$2==s {print $1}'); do kill $k 2>/dev/null; done
sleep 20
echo "hy done rc=$rc"; exit $rc
