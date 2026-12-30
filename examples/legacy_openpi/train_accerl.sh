#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
OPENPI_ROOT="${OPENPI_ROOT:-$REPO/../openpi}"
ENV_DIR=/mnt/data1/lcx1/env_pi
LIBERO=/mnt/data1/LIBERO
MODEL_DIR="$ENV_DIR/weights/pi05_libero_pt"
MODEL_CKPT="${MODEL_CKPT:-$OPENPI_ROOT/output/checkpoints/pi05_libero_full-noise-rms0.155-seed42.safetensors}"
INIT_TRAINABLE_CKPT="${INIT_TRAINABLE_CKPT:-}"
PYTHON="${PYTHON:-$ENV_DIR/python/bin/python}"
OUTPUT_DIR="${OUTPUT_DIR:-$REPO/output/legacy_openpi}"

GPU_IDS=0,1
BENCHMARK=libero_spatial
TASK_ID=0
SEED=0
TRAIN_ITERS=100000
MINIBATCH=4
ACCUMULATION_STEPS=32
INFERENCE_BATCH=32
ROLLOUT_WORKERS=8
ROLLOUT_LOCAL_BUF=8
REPLAY_CAPACITY=512
NUM_CPUS=
OBJECT_STORE_GB=2
MAX_EPISODE_STEPS=300
ACTION_CHUNK_STEPS=10
DENOISE_STEPS=10
NOISE_LEVEL=0.5
TRAINABLE_SCOPE=action_expert_and_heads
COMPUTE_DTYPE=bfloat16
POLICY_LR=1e-5
VALUE_LR=1e-4
LR_SCHEDULE=cosine
POLICY_WARMUP=200
VALUE_WARMUP=200
GAMMA=0.99
GAE_LAMBDA=0.95
CLIP_EPS=0.2
VALUE_COEF=0.5
ENTROPY_COEF=0.0
KL_COEF=0.01
PATH_LOGPROB_REDUCE=sum
LOG_RATIO_CLIP=20.0
MAX_POLICY_LAG=0
MAX_SAMPLE_REUSE=1
CKPT_EVERY=2000
EXP_NAME="${EXP_NAME:-pi05_accerl_full_noise_rms0.155_seed42}"

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$GPU_IDS}
export PYTHONPATH="$OPENPI_ROOT/src:$OPENPI_ROOT/packages/openpi-client/src:$LIBERO:$ENV_DIR/ray_monitoring"
export PATH="$ENV_DIR/ray_monitoring_bin:$PATH"
export OPENPI_DATA_HOME="$ENV_DIR/cache/openpi"
export LIBERO_CONFIG_PATH="$ENV_DIR/libero"
export TORCH_EXTENSIONS_DIR="$ENV_DIR/cache/torch_extensions"
export RAY_TMPDIR="$ENV_DIR/cache/ray"
export NUMBA_CACHE_DIR="$ENV_DIR/cache/numba"
export XDG_CACHE_HOME="$ENV_DIR/cache"
export MPLCONFIGDIR="$ENV_DIR/cache/matplotlib"
export NUMBA_DISABLE_JIT=1
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 RAY_ADDRESS=local

mkdir -p "$TORCH_EXTENSIONS_DIR" "$RAY_TMPDIR" "$OUTPUT_DIR/logs" "$OUTPUT_DIR/checkpoints"
cd "$REPO"

args=(
    --backend pi05
    --checkpoint-path "$MODEL_CKPT"
    --reference-dir "$MODEL_DIR/assets/physical-intelligence/libero"
    --assets-dir "$MODEL_DIR/assets"
    --libero-repo-dir "$LIBERO"
    --rollout-python "$PYTHON"
    --benchmark "$BENCHMARK"
    --task-id "$TASK_ID"
    --seed "$SEED"
    --num-trainer-gpus 1
    --num-inference-actors 1
    --num-rollout-workers "$ROLLOUT_WORKERS"
    --object-store-memory-gb "$OBJECT_STORE_GB"
    --train-iters "$TRAIN_ITERS"
    --train-batch-size "$MINIBATCH"
    --accumulation-steps "$ACCUMULATION_STEPS"
    --inference-batch "$INFERENCE_BATCH"
    --rollout-local-buf "$ROLLOUT_LOCAL_BUF"
    --replay-capacity "$REPLAY_CAPACITY"
    --max-episode-steps "$MAX_EPISODE_STEPS"
    --action-chunk-steps "$ACTION_CHUNK_STEPS"
    --num-denoise-steps "$DENOISE_STEPS"
    --sample-method flow_noise
    --noise-level "$NOISE_LEVEL"
    --trainable-scope "$TRAINABLE_SCOPE"
    --compute-dtype "$COMPUTE_DTYPE"
    --policy-lr "$POLICY_LR"
    --value-lr "$VALUE_LR"
    --lr-schedule "$LR_SCHEDULE"
    --policy-warmup-steps "$POLICY_WARMUP"
    --value-warmup-steps "$VALUE_WARMUP"
    --gamma "$GAMMA"
    --gae-lambda "$GAE_LAMBDA"
    --clip-eps "$CLIP_EPS"
    --value-coef "$VALUE_COEF"
    --entropy-coef "$ENTROPY_COEF"
    --kl-coef "$KL_COEF"
    --path-logprob-reduce "$PATH_LOGPROB_REDUCE"
    --log-ratio-clip "$LOG_RATIO_CLIP"
    --max-policy-lag "$MAX_POLICY_LAG"
    --max-sample-reuse "$MAX_SAMPLE_REUSE"
    --ckpt-every-steps "$CKPT_EVERY"
    --log-dir "$OUTPUT_DIR/logs"
    --ckpt-dir "$OUTPUT_DIR/checkpoints/$EXP_NAME"
    --exp-name "$EXP_NAME"
)

if [[ -n "$NUM_CPUS" ]]; then
    args+=(--num-cpus "$NUM_CPUS")
fi
if [[ -n "$INIT_TRAINABLE_CKPT" ]]; then
    args+=(--init-trainable-ckpt "$INIT_TRAINABLE_CKPT")
fi

"$PYTHON" -m accerl.legacy.AcceRL_run.run "${args[@]}" "$@" --dry-run
for arg in "$@"; do
    if [[ "$arg" == --dry-run ]]; then exit 0; fi
done
"$PYTHON" -c 'import torch; assert torch.cuda.device_count() == 2, "Exactly two visible GPUs are required"'
"$PYTHON" -m accerl.legacy.AcceRL_run.run "${args[@]}" "$@" 2>&1 | tee "$OUTPUT_DIR/logs/${EXP_NAME}_$(date +%Y%m%d_%H%M%S).log"
