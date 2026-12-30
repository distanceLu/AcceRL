#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
python_bin="${PYTHON:-/mnt/data1/lcx1/env_pi/python/bin/python}"
model_ckpt="${MODEL_CKPT:-/cpfs01/lcx1_workspace/openpi/output/checkpoints/pi05_libero_full-noise-rms0.155-seed42.safetensors}"
output_dir="${OUTPUT_DIR:-$repo_root/output}"
experiment="${EXP_NAME:-pi05_accerl_full_noise_rms0.155_seed42}"
checkpoint_dir="$output_dir/checkpoints/$experiment"
eval_script="$repo_root/examples/pi05_libero/eval.py"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

if [[ ${1:-} == --help || ${1:-} == -h ]]; then
    exec "$python_bin" "$eval_script" --help
fi

checkpoint="${ACCERL_CKPT:-$checkpoint_dir}"

legacy_args=()
if [[ -z "${ACCERL_CONFIG:-}" ]]; then
    legacy_args+=(--accerl-init-ckpt "$model_ckpt")
fi
exec "$python_bin" "$eval_script" --models accerl \
    "${legacy_args[@]}" --accerl-ckpt "$checkpoint" \
    --benchmark libero_spatial --task-ids 0 --episodes 10 --execute-horizon 10 \
    --device cuda:0 --output-dir "$output_dir/eval/$experiment" "$@"
