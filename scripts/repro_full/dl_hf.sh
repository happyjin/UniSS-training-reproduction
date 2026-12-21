#!/bin/bash
# Download the three private HF repos the guides use (run inside cleanroom.sh).
M=/opt/dlami/nvme/jasonleeeli/softwares/miniforge3/bin
R=/opt/dlami/nvme/jasonleeeli/work/repro_full
cd $R/hf
$M/hf download happyjason/simul-s2st-checkpoints --local-dir hf_ckpt --max-workers 16 > $R/logs/dl_ckpt.log 2>&1 && echo CKPT_DONE >> $R/logs/dl_ckpt.log &
$M/hf download happyjason/simul-s2st-ami-zh --repo-type dataset --local-dir hf_ami_zh --max-workers 16 > $R/logs/dl_ami.log 2>&1 && echo AMI_DONE >> $R/logs/dl_ami.log &
$M/hf download happyjason/simul-s2st-train-data --repo-type dataset --local-dir hf_data --max-workers 16 > $R/logs/dl_data.log 2>&1 && echo DATA_DONE >> $R/logs/dl_data.log &
wait
echo ALL_DL_DONE
