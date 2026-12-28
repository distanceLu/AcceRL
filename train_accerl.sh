#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export PYTHON="${PYTHON:-/mnt/data1/lcx1/env_pi/python/bin/python}"
export MODEL_CKPT="${MODEL_CKPT:-/cpfs01/lcx1_workspace/openpi/output/checkpoints/pi05_libero_full-noise-rms0.155-seed42.safetensors}"
export OUTPUT_DIR="${OUTPUT_DIR:-$repo_root/output}"

exec bash "$repo_root/examples/pi05_libero/train.sh" "$@"
