#!/usr/bin/env bash
# change 70: start ext_omni.sh only after SeamlessStreaming (stacked, not pool-managed) has finished, so the one-card omni engine
# (~122 GB) never shares a card with a Seamless shard.
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
until [ -e eval_outputs/sst_hsmm_v1/ext/seam/DONE ]; do sleep 60; done
bash experiments/sst_hsmm_v1/ext_omni.sh > logs/sst_hsmm_v1/ext_omni.log 2>&1 < /dev/null 8>&- 9>&-
