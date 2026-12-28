#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_DIR=/mnt/data1/lcx1/env_pi
LIBERO=/mnt/data1/LIBERO
INIT_TRAINABLE_CKPT="${INIT_TRAINABLE_CKPT:-}"
PYTHON="${PYTHON:-python}"
OUTPUT_DIR="${OUTPUT_DIR:-$PWD/output}"

EXP_NAME="${EXP_NAME:-pi05_accerl_full_noise_rms0.155_seed42}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export PYTHONPATH="$LIBERO:$ENV_DIR/ray_monitoring"
export PATH="$ENV_DIR/ray_monitoring_bin:$PATH"
export OPENPI_DATA_HOME="$ENV_DIR/cache/openpi"
export LIBERO_CONFIG_PATH="$ENV_DIR/libero"
export TORCH_EXTENSIONS_DIR="$ENV_DIR/cache/torch_extensions"
export RAY_TMPDIR="$ENV_DIR/cache/ray"
export NUMBA_CACHE_DIR="$ENV_DIR/cache/numba"
export XDG_CACHE_HOME="$ENV_DIR/cache"
export MPLCONFIGDIR="$ENV_DIR/cache/matplotlib"
export MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa NUMBA_DISABLE_JIT=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 RAY_ADDRESS=local

mkdir -p "$TORCH_EXTENSIONS_DIR" "$RAY_TMPDIR" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/checkpoints"
cd "$REPO"

config="${ACCERL_CONFIG:-$REPO/../../src/configs/pi05_libero.toml}"
args=(--config "$config" --rollout-python "$PYTHON" --log-dir "$OUTPUT_DIR/logs"
      --ckpt-dir "$OUTPUT_DIR/checkpoints/$EXP_NAME" --exp-name "$EXP_NAME")
if [[ -z "${ACCERL_CONFIG:-}" && -n "${MODEL_CKPT:-}" ]]; then
    args+=(--checkpoint-path "$MODEL_CKPT")
fi
if [[ -n "${NUM_CPUS:-}" ]]; then args+=(--num-cpus "$NUM_CPUS"); fi
if [[ -n "$INIT_TRAINABLE_CKPT" ]]; then args+=(--init-trainable-ckpt "$INIT_TRAINABLE_CKPT"); fi

"$PYTHON" -m accerl.cli.train "${args[@]}" "$@" --dry-run
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then exit 0; fi
done
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 2, "Exactly two visible GPUs are required"'
"$PYTHON" -m accerl.cli.train "${args[@]}" "$@" 2>&1 | tee "$OUTPUT_DIR/logs/${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"
