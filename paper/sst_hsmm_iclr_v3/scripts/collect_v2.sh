#!/usr/bin/env bash
# ICLR v2: final cluster bootstraps + COMET + copies of the analysis JSONs into paper/sst_hsmm_iclr_v2/data (refuses to overwrite).
set -uo pipefail
cd /opt/dlami/nvme/jasonleeeli/projects/UniSS
P=paper/sst_hsmm_iclr_v2/data; S=eval_outputs/sst_hsmm_v1/v2stats; L=logs/sst_hsmm_v1/v2collect
PYQ=/opt/dlami/nvme/jasonleeeli/conda_envs/qwen3omni/bin/python
mkdir -p $P $L
for f in boot_main boot_abl boot_base heldout comet; do [ -e $P/$f.json ] && { echo "exists $P/$f.json"; exit 1; }; done
EXT=("ext:ext/seam/run_{d}" "ext:ext/xt" "ext:ext/hytts/hy-std-w4" "ext:ext/hytts/hy-sc-w4" "ext:ext/omni/run_{d}")
SYS=(B_b p3v2la2 p3v2la3 p3v2hk1 p3v2hk2 p3v2hk3 p3v2lacv p3v2gs p3v2gj p3v2taf p3v2una p3v2lr p3v2mlp p3v2gru p3v2disc p3hk p3v2t85 p3hk2 p3v2lat p3v2orc p3v2off p3v2cf85 p3v2cf95 "${EXT[@]}")
PYTHONPATH=. OMP_NUM_THREADS=8 $PYQ -m experiments.sst_hsmm_v1.v2_boot --ref p3v2cf --sys "${SYS[@]}" --unit pair --n 1000 --out $P/boot_main.json > $L/boot_main.log 2>&1 &
PYTHONPATH=. OMP_NUM_THREADS=8 $PYQ -m experiments.sst_hsmm_v1.v2_boot --ref p3hk --sys p3v2nv p3v2ncv p3v2nt p3v2nc p3v2nr --unit pair --n 1000 --out $P/boot_abl.json > $L/boot_abl.log 2>&1 &
PYTHONPATH=. OMP_NUM_THREADS=8 $PYQ -m experiments.sst_hsmm_v1.v2_boot --ref p3v2bla2 --sys p3v2base B_b --unit pair --n 1000 --out $P/boot_base.json > $L/boot_base.log 2>&1 &
PYTHONPATH=. OMP_NUM_THREADS=8 $PYQ -m experiments.sst_hsmm_v1.v2_boot --ref p3v2cf --sys p3v2cf p3hk --unit rec --n 1000 --out $P/boot_main_rec.json > $L/boot_rec.log 2>&1 &
$PYQ - <<'PY'
import json, glob, os
F = "eval_outputs/sst_hsmm_v1/v2fit"
H = {os.path.basename(os.path.dirname(p)).replace("m_", "", 1): {k: v for k, v in json.load(open(p)).items() if k != "config"}
     for p in glob.glob(f"{F}/m_*/heldout.json") + glob.glob(f"{F}/eff_*/heldout.json")}
json.dump(H, open("paper/sst_hsmm_iclr_v2/data/heldout.json", "x"), indent=1)
print("heldout", sorted(H))
PY
for f in onpol ca_latency zero; do cp -n $S/$f.json $P/$f.json; done
cp -n eval_outputs/sst_hsmm_v1/v2fit/cf_audit.json $P/cf_audit.json
cp -n $S/boot_lacvref_t85.json $P/boot_lacvref_t85.json
# COMET (one GPU, stacked: the card with the most free memory)
PYTHONPATH=. $PYQ -m experiments.sst_hsmm_v1.v2_comet_dump --out $S/comet_dump.jsonl p3v2cf "${SYS[@]}" > $L/comet_dump.log 2>&1 || echo "comet dump failed"
g=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | sort -t, -k2 -n -r | head -1 | cut -d, -f1)
CUDA_VISIBLE_DEVICES=$g HF_HOME=/opt/dlami/nvme/jasonleeeli/cache/huggingface /opt/dlami/nvme/jasonleeeli/venvs/comet/bin/python \
  experiments/sst_hsmm_v1/pf_comet_score.py --dump $S/comet_dump.jsonl --out $P/comet.json > $L/comet.log 2>&1 || echo "comet failed"
wait
echo "collect done $(ls $P)"
