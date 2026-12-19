#!/usr/bin/env bash
# Build the dedicated X-Translator venv (inference only). Never touches existing envs.
set -uo pipefail
V=/opt/dlami/nvme/jasonleeeli/venvs/xtranslator
SRC=/opt/dlami/nvme/jasonleeeli/research_sources/baselines_20261112
if [ ! -x "$V/bin/python" ]; then
  /opt/dlami/nvme/jasonleeeli/conda_envs/uniss-eval/bin/python -m venv "$V" || { echo VENV_FAIL; exit 1; }
fi
P="$V/bin/python -m pip"
$P install -U pip wheel setuptools
echo "== stage1 qwen-asr[vllm]"
$P install "qwen-asr[vllm]==0.0.6" || { echo STAGE1_FAIL; exit 1; }
$P freeze | grep -i -E "^(torch|transformers|numpy|vllm)==" > "$V/core_pins.txt"
cat "$V/core_pins.txt"
echo "== stage2 torchaudio matching torch"
TV=$(grep -i '^torch==' "$V/core_pins.txt" | cut -d= -f3)
$P install "torchaudio==$TV" -c "$V/core_pins.txt" || echo TORCHAUDIO_FAIL
$P freeze | grep -i -E "^(torch|torchaudio|transformers|numpy|vllm)==" > "$V/core_pins.txt"
echo "== stage3 xtranslate backend deps"
$P install -c "$V/core_pins.txt" fastapi "uvicorn[standard]" requests soxr modelscope packaging addict "datasets<3" pillow simplejson sortedcontainers "websockets<16" || echo STAGE3_FAIL
echo "== stage4 x-voice (no-deps) + deps one by one"
$P install --no-deps -e "$SRC/X-Voice" || echo XVOICE_EDITABLE_FAIL
for d in addict "accelerate>=0.33.0" bg_text_normalizer cached_path click datasets deepfilternet "ema_pytorch>=0.5.2" epitran finnsyll g2pk "hydra-core>=1.3.0" jieba fastlid fasttext librosa matplotlib nemo_text_processing num2words phonemizer pydub pyloudnorm pykakasi pypinyin pyphen pythainlp pyopenjtalk python-crfsuite rjieba regex safetensors simplejson soundfile tomli torchcodec torchdiffeq "tqdm>=4.65.0" transformers_stream_generator unidecode vocos wandb WeTextProcessing "x_transformers>=1.31.14" xphonebr einops omegaconf; do
  echo "-- $d"; $P install -c "$V/core_pins.txt" "$d" || echo "DEP_FAIL $d"
done
echo "== stage5 espeak-ng pinned commit into private prefix"
E=$V/opt/espeak-ng
if [ ! -x "$E/bin/espeak-ng" ]; then
  B=$SRC/espeak-ng-build
  if [ ! -d "$B/espeak-ng" ]; then mkdir -p "$B" && git clone https://github.com/espeak-ng/espeak-ng.git "$B/espeak-ng"; fi
  git -C "$B/espeak-ng" checkout --detach b0b605c8a80f76c4c19e18033c6780c3cc4afc5b
  cmake -S "$B/espeak-ng" -B "$B/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$E" -DBUILD_SHARED_LIBS=ON -DENABLE_TESTS=OFF \
    && cmake --build "$B/build" -j32 && cmake --install "$B/build" || echo ESPEAK_FAIL
fi
ls "$E/lib"* 2>/dev/null
$P freeze > "$V/freeze_final.txt"
echo INSTALL_FINISHED
