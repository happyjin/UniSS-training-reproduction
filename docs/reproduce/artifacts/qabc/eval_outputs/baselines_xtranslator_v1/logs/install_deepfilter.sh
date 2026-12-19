#!/usr/bin/env bash
# DeepFilterLib 0.5.6 has no cp312 wheel: build it with a private Rust toolchain (inside the xtranslator venv tree).
set -uo pipefail
V=/opt/dlami/nvme/jasonleeeli/venvs/xtranslator
export RUSTUP_HOME=$V/opt/rustup CARGO_HOME=$V/opt/cargo
if [ ! -x "$CARGO_HOME/bin/cargo" ]; then
  mkdir -p "$V/opt"
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs -o "$V/opt/rustup-init.sh" || { echo RUSTUP_DL_FAIL; exit 1; }
  sh "$V/opt/rustup-init.sh" -y --no-modify-path --profile minimal --default-toolchain stable || { echo RUSTUP_FAIL; exit 1; }
fi
export PATH=$CARGO_HOME/bin:$PATH
cargo --version
$V/bin/python -m pip install -c "$V/core_pins.txt" "maturin>=1,<2" || echo MATURIN_FAIL
$V/bin/python -m pip install -c "$V/core_pins.txt" "deepfilterlib==0.5.6" || { echo DFLIB_FAIL; exit 1; }
$V/bin/python -m pip install --no-deps "deepfilternet==0.5.6" || echo DFNET_FAIL
$V/bin/python -m pip install -c "$V/core_pins.txt" appdirs loguru || echo DFDEPS_FAIL
$V/bin/python -m pip freeze > "$V/freeze_after_df.txt"
echo DF_INSTALL_FINISHED
