#!/usr/bin/env bash
# Download X-Translator default backend weights (inference only). No deletion; refuse to overwrite completed dirs.
set -uo pipefail
HF=/opt/dlami/nvme/jasonleeeli/venvs/vllm_omni_030/bin/hf
MS=/opt/dlami/nvme/jasonleeeli/venvs/tts_schemes/bin/modelscope
D=/opt/dlami/nvme/jasonleeeli/models/xtranslator
export HF_HUB_ENABLE_HF_TRANSFER=0
dl() { local repo=$1 dir=$2; shift 2
  if [ -f "$D/$dir/.done" ]; then echo "skip $repo"; return 0; fi
  for t in 1 2 3; do
    echo "$(date -u +%FT%TZ) start $repo try $t"
    if $HF download "$repo" --local-dir "$D/$dir" "$@"; then date -u +%FT%TZ > "$D/$dir/.done"; echo "$(date -u +%FT%TZ) done $repo"; return 0; fi
    sleep 20
  done
  echo "FAILED $repo"; return 1; }
dl Qwen/Qwen3-ASR-1.7B Qwen3-ASR-1.7B
dl XRXRX/X-Voice X-Voice
dl charactr/vocos-mel-24khz vocos-mel-24khz
dl NiuTrans/LMT-60-8B LMT-60-8B
if [ ! -f "$D/campplus/.done" ]; then
  $MS download --model iic/speech_campplus_sv_zh-cn_16k-common --local_dir "$D/campplus" && date -u +%FT%TZ > "$D/campplus/.done" && echo "done campplus"
fi
echo ALL_DOWNLOADS_FINISHED
