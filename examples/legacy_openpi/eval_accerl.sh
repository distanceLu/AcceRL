#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ENV_DIR=/mnt/data1/lcx1/env_pi
PYTHON="${PYTHON:-$ENV_DIR/python/bin/python}"

OPENPI_ROOT="${OPENPI_ROOT:-$REPO/../../../openpi}"
BASE_CKPT="${MODEL_CKPT:-$OPENPI_ROOT/output/checkpoints/pi05_libero_full-noise-rms0.155-seed42.safetensors}"
LIBERO_CKPT=""
ACCERL_CKPT=""
ACCERL_INIT_CKPT="${ACCERL_INIT_CKPT:-$BASE_CKPT}"
ASSETS_DIR="/mnt/data1/lcx1/env_pi/weights/pi05_libero_pt/assets"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/../../output/legacy_openpi}/eval"

GPU_ID=5
DEVICE=cuda:0
BENCHMARK=libero_spatial
TASK_IDS=(0)
EPISODES=10
MAX_EPISODE_STEPS=300
EXECUTE_HORIZON=1
DENOISE_STEPS=10
SEED=0
ACCERL_TRAINABLE_SCOPE=action_expert_and_heads

selected_models=()
for argument in "$@"; do
    case "$argument" in
        --base-ckpt|--base-ckpt=*) selected_models+=(pi05_base) ;;
        --libero-ckpt|--libero-ckpt=*) selected_models+=(pi05_libero) ;;
        --accerl-ckpt|--accerl-ckpt=*) selected_models+=(accerl) ;;
    esac
done

if ((${#selected_models[@]} == 0)); then
    [[ -z "$BASE_CKPT" ]] || selected_models+=(pi05_base)
    [[ -z "$LIBERO_CKPT" ]] || selected_models+=(pi05_libero)
    [[ -z "$ACCERL_CKPT" ]] || selected_models+=(accerl)
fi

if ((${#selected_models[@]} == 0)); then
    echo "No checkpoints selected. Set at least one checkpoint path." >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$GPU_ID}
export PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
cd "$REPO"

exec "$PYTHON" eval_accerl.py \
    --models "${selected_models[@]}" \
    --base-ckpt "$BASE_CKPT" \
    --libero-ckpt "$LIBERO_CKPT" \
    --accerl-ckpt "$ACCERL_CKPT" \
    --accerl-init-ckpt "$ACCERL_INIT_CKPT" \
    --assets-dir "$ASSETS_DIR" \
    --output-dir "$OUTPUT_DIR" \
    --device "$DEVICE" \
    --benchmark "$BENCHMARK" \
    --task-ids "${TASK_IDS[@]}" \
    --episodes "$EPISODES" \
    --max-episode-steps "$MAX_EPISODE_STEPS" \
    --execute-horizon "$EXECUTE_HORIZON" \
    --num-denoise-steps "$DENOISE_STEPS" \
    --seed "$SEED" \
    --accerl-trainable-scope "$ACCERL_TRAINABLE_SCOPE" \
    "$@"
