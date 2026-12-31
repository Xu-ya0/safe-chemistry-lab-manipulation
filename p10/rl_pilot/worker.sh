#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"/../..
F="$PWD"
LABUTOPIA_DIR="${LABUTOPIA_DIR:-$F/../v8_labutopia/LabUtopia}"
PYTHON_BIN="${PYTHON_BIN:-$F/../Our-V1-VisualDP/env/bin/python}"
export PANDA_ASSET_DIR="${PANDA_ASSET_DIR:-$(cd "$LABUTOPIA_DIR/.." && pwd)/panda}"
if [ -n "${DP_WEIGHTS_DIR:-}" ]; then
    export DP_WEIGHTS_DIR
fi
export FAST5_LIMIT_N=10.0 FAST5_DELTA=0.005 FAST5_BUDGET=0.1 FAST5_ANTICIPATE=0
export FAST5_NATIVE_CBF=0 FAST5_SMOOTH_DAMP=0 FAST5_SHARED_DQ_MAX=0
unset P1_PROBE TRIAL SMOKE RESIDUAL_CKPT
export OMNI_KIT_ACCEPT_EULA=YES OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$LABUTOPIA_DIR"
export PYTHONPATH="$LABUTOPIA_DIR:$F:$F/vendor/src:$F/vendor/encoder_v1:$F/vendor/v6_src"
ulimit -c 0
exec "$PYTHON_BIN" -u -m p10.rl_pilot.launch --headless --no-video --config-name level1_"$SCENE"
