#!/usr/bin/env bash
# install vLLM 0.31.0 + simulst 0.1.0 + SimulInfer 0.5.18 into the dedicated venv venvs/hysimulmt only
set -euo pipefail
V=/opt/dlami/nvme/jasonleeeli/venvs/hysimulmt
export PIP_CACHE_DIR=/opt/dlami/nvme/jasonleeeli/cache/pip_hysimulmt
echo "[$(TZ=Europe/Prague date +%F' '%T)] step1 vllm+simulst"
$V/bin/python -m pip install --upgrade pip
$V/bin/python -m pip install "vllm[audio]==0.31.0" "simulst==0.1.0"
echo "[$(TZ=Europe/Prague date +%F' '%T)] step2 simulinfer deps"
$V/bin/python -m pip install "fastapi>=0.115,<1" "uvicorn[standard]>=0.30,<1" "httpx>=0.27,<1" "soundfile>=0.12,<1" \
  "python-multipart>=0.0.18,<1" "websockets>=14,<16" "jinja2>=3.1,<4" "soxr>=0.5,<2" "imageio-ffmpeg>=0.5,<1"
$V/bin/python -m pip install --no-deps /opt/dlami/nvme/jasonleeeli/models/hysimulmt_src/Hy-SimulMT/SimulInfer
echo "[$(TZ=Europe/Prague date +%F' '%T)] step3 fireredvad dry-run"
$V/bin/python -m pip install --dry-run "fireredvad[cpu]>=0.0.2,<0.1" 2>&1 | tail -5
echo "[$(TZ=Europe/Prague date +%F' '%T)] INSTALL_DONE"
