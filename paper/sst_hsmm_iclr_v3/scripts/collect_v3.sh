#!/usr/bin/env bash
# ICLR v3: copy the v3 bootstraps (one item set = items common to every Table 1 system) into data/v3 (refuses to overwrite).
# Bootstraps: experiments/sst_hsmm_v1/v2_boot.py, --unit pair --n 1000; boot_main_v3 = ref p3v2cf over all systems incl. p3v2bla2 /
# p3v2base; ladder_ref_<R> = ref R over B_b p3v2bla2 p3v2base p3v2la2 p3v2lacv p3v2una p3v2lr p3hk p3v2cf + 5 external systems;
# boot_rq3 = ref p3hk over the certificate ablations, estimators, p3v2una and p3v2cf (own common item set, no externals).
set -euo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
S=eval_outputs/sst_hsmm_v1/v2stats/v3main; P=paper/sst_hsmm_iclr_v3/data/v3
mkdir -p $P
for f in boot_main_v3 boot_rq3 ladder_ref_B_b ladder_ref_p3v2bla2 ladder_ref_p3v2la2 ladder_ref_p3v2una ladder_ref_p3hk ladder_ref_p3v2base; do
  [ -e $P/$f.json ] && { echo "exists $P/$f.json"; exit 1; }
  cp -n $S/$f.json $P/$f.json
done
echo "copied $(ls $P | wc -l) files"
