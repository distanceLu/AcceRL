#!/usr/bin/env bash
set -euo pipefail

repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

# 运行环境与输出目录。当前需要两张可见 GPU，分别用于训练和推理。
export PYTHON="${PYTHON:-/mnt/data1/lcx1/env_pi/python/bin/python}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1,0}"
export OUTPUT_DIR="${OUTPUT_DIR:-$repo_root/output}"
export EXP_NAME="${EXP_NAME:-pi05_accerl_full_noise_rms0.155_seed42}"
export NUM_CPUS="${NUM_CPUS:-}"  # 留空由 Ray 自动检测
export INIT_TRAINABLE_CKPT="${INIT_TRAINABLE_CKPT:-}"  # 可选，加载可训练权重并重新初始化优化器

launcher="$repo_root/examples/pi05_libero/train.sh"

# 自定义 TOML 可以选择其他后端，直接交给通用启动脚本处理。
if [[ -n "${ACCERL_CONFIG:-}" ]]; then
    exec bash "$launcher" "$@"
fi

# 默认 π0.5 + LIBERO 实验。可直接改下面的值，或在启动命令末尾传同名参数覆盖。
export MODEL_CKPT="${MODEL_CKPT:-/cpfs01/lcx1_workspace/openpi/output/checkpoints/pi05_libero_full-noise-rms0.155-seed42.safetensors}"
assets_dir=/mnt/data1/lcx1/env_pi/weights/pi05_libero_pt/assets

args=(
    # 任务与采样
    --libero-repo-dir /mnt/data1/LIBERO
    --benchmark libero_spatial
    --task-id 2
    --seed 0
    --max-episode-steps 300
    --action-chunk-steps 10
    --no-libero-hard-reset
    --num-rollout-workers 8
    --inference-batch 32
    --inference-timeout-ms 10
    --object-store-memory-gb 2
    --reset-timeout-seconds 3000
    --rollout-request-timeout-seconds 120
    --replay-wait-timeout-seconds 600

    # 回放缓存。容量按轨迹段计，段长与复用次数按动作块计。
    --rollout-local-buf 8
    --replay-capacity 512
    --max-policy-lag 0      # 0 表示关闭版本过滤
    --max-sample-reuse 1    # 0 表示不限复用次数

    # 每次更新使用 train-batch-size × accumulation-steps 个动作块。
    --train-iters 10000000
    --train-batch-size 16
    --accumulation-steps 16
    --policy-lr 1e-5
    --value-lr 1e-4
    --lr-schedule cosine
    --policy-warmup-steps 200
    --value-warmup-steps 200
    --use-bf16

    # PPO 与优势估计
    --gamma 0.99
    --gae-lambda 0.95
    --recompute-value
    --clip-eps 0.2
    --value-coef 0.5
    --entropy-coef 0.0
    --kl-coef 0.01
    --path-logprob-reduce sum
    --log-ratio-clip 20.0

    # π0.5 模型与动作生成
    --assets-dir "$assets_dir"
    --reference-dir "$assets_dir/physical-intelligence/libero"
    --train-config-name pi05_libero
    --no-checkpoint-uses-extra-delta-transform
    --trainable-scope action_expert_and_heads
    --compute-dtype bfloat16
    --num-denoise-steps 10
    --sample-method flow_noise
    --noise-level 0.5

    # 日志与权重保存间隔，单位为优化器更新次数。
    --log-every-steps 1
    --ckpt-every-steps 2000
)

exec bash "$launcher" "${args[@]}" "$@"
