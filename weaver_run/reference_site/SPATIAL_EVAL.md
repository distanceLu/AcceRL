# Spatial 三任务的独立冻结复评

使用原站已有的 `run.sh` 和已发布的维护分支。以下示例只做 CPU 检查。将两个大写变量替换为已完成的三任务训练实验名和全新的评测名。相同权重重复复评可以用两个不同的臂名。

```bash
./run.sh unified-eval \
    --id "$NEW_EVAL_ID" \
    --arms "repeat1=accerl:${SOURCE_ID}@480000,repeat2=accerl:${SOURCE_ID}@480000" \
    --trace-first-action --eval-profile no_cudnn_sdp --check-only
```

核对 `git_commit`、训练步、评测臂和 `eval_workers_per_gpu`。正式任务使用相同参数去掉 `--check-only`。每次新建输出，不能在旧评测目录里换并发度续跑。

## 数值配置

- `--eval-profile no_cudnn_sdp` 在独立评测进程禁用 cuDNN 缩放点积注意力。它可能改变首块模型输出乃至整局成败，所有需要对照的权重应在同一协议下重新评测。旧成绩分开保存。
- 通过 `run.sh unified-eval` 提交，所有臂都是 AcceRL，且同时指定以上配置和 `--trace-first-action` 时，默认每卡 6 进程。追踪标志、后端和并发度会写入回执。显式传 `--eval-workers-per-gpu 1` 可回到同一数值配置的单进程参照。允许的进程数是 1、2、4、6。
- 默认选择针对原站四张 H20 及该单目 BF16 模型。每个进程单独载入权重，批量保持为 1。模型、卡型、可用显存或依赖变动后，先以低并发核验资源和一致性。混合框架、未启用这套配置的评测、训练及训练随附的评测没有自动升到六进程。
- 每个进程只从本卡原始分片取任务。同一初态的两种解码归同一进程，任务顺序可由回执还原。并发时，请保留各臂的 `eval-*` 目录和所有分片回执。

## 比较吞吐前先验收

在原站开发仓库中，使用原站 Python 环境。路径指向两份已完成评测各自的臂目录，第一份为单进程，第二份为多进程。

```bash
python -B -m weaver_run.reference_site.compare_spatial_workers "$SINGLE_ARM" "$PARALLEL_ARM"
```

仅在 `exact` 为真时引用 `verified_speedup`。若任一局输入、首块输出、完整动作 token 摘要、步数、终止类型或回报不一致，应先排查差异。验证结果的范围仅限当前硬件、软件、权重和案例。报告完整评测臂耗时，包括加载和尾部等待，并单列全部进程同时工作时的利用率。训练权重交付时间与评测耗时分开计算。
