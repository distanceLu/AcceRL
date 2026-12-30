# AcceRL

Asynchronous PPO with freshness-aware trajectory replay. The optional pi05 backend uses the installed OpenPI model package. Ray worker interpreters must have the same packages and accessible assets.

In a Python 3.11 environment with the OpenPI repository's pinned dependencies (including its pinned lerobot revision), install from your workspace:

```sh
python -m pip install -e ./openpi/packages/openpi-client -e ./openpi -e './AcceRL[pi05]'
python -m accerl.cli.train --backend pi05 --help
```

The local LIBERO training preset is `MODEL_CKPT=/absolute/path/to/model.safetensors bash examples/pi05_libero/train.sh --dry-run`. Review its CUDA, cache and asset paths first. Remove `--dry-run` for two-GPU training. Use `python examples/pi05_libero/eval.py --help` for evaluation. Data, weights and LIBERO are not vendored. Install LIBERO in the rollout environment.

AcceRL owns the RL runtime and pi05 PPO math. OpenPI supplies the model, supervised fine-tuning, observation and action transforms, and the shared LIBERO rendering helpers. The pi05 adapter uses `openpi.policies.libero_adapter` and `openpi.shared.libero_rendering`. OpenPI can run its evaluation scripts independently of AcceRL.

## Original OpenPI training entry points

The former OpenPI runner and RL modules are available under `accerl.legacy.AcceRL_run` and `accerl.legacy.rl`. The pi05 algorithms are shared with the main trainer through `accerl.adapters.pi05.rl`. Use these commands from the AcceRL root to keep the original experiment settings separate from the main preset.

```sh
bash examples/legacy_openpi/train_accerl.sh --dry-run
bash examples/legacy_openpi/eval_accerl.sh --help
python -m accerl.legacy.rl.run_pi05_libero_rl --help
python -m accerl.legacy.rl.run_pi05_openpi_server --help
python -m accerl.legacy.rl.run_pi05_libero_rollout --help
python -m accerl.legacy.rl.run_pi05_deepspeed_trainer --help
```

For either Ray trainer, pass `--render-backend egl` to render on the inference GPU or add `--render-gpu GPU-...` to select a physical GPU by UUID. The standalone HTTP rollout client requires an explicit UUID for EGL. The legacy OpenVLA backend requires the external `experiments`, `prismatic` and OpenVLA `rl` packages.

The original experiment notes are in `docs/legacy_openpi`. Their paths refer to the pre-migration checkout. The synthetic Flow-PPO prototype is in `examples/legacy_openpi/scripts`.

## PPO backends

Keep using `bash train_accerl.sh` and `bash eval_accerl.sh --episodes 1`. A saved step has a JSON sidecar describing its backend/model options. Only load trusted checkpoint files. For legacy pi05 steps without a sidecar, the original base checkpoint and scope flags still apply.

To add another PPO model for LIBERO, implement the contracts in `src/core/interfaces.py` in an installed adapter package and point a TOML experiment at it:

```toml
factory = "your_package.backend:Factory"
[defaults]
libero_repo_dir = "/mnt/data1/LIBERO"
# Include the adapter's own model options here.
```

Set `ACCERL_CONFIG=/absolute/path/to/experiment.toml` and a distinct `EXP_NAME` for both scripts. The CLI loads backend-specific arguments from the factory; an explicit CLI argument overrides a TOML default. CPU IO encodes observations and decodes action chunks. Each training sample carries private, fixed-shape NumPy arrays (pad/mask variable length in the adapter). Loss receives a sliced minibatch and returns a scalar differentiable tensor plus numeric metrics. Parameter groups must each declare a unique name and initial lr; the value group uses the value warmup, all other groups use the policy warmup. Runtime owns backward, stepping, versions and replay. Weight synchronization uses the adapter's ordered parameter/buffer pairs. Evaluation restores model options from the saved sidecar, not from the training CLI.

The runtime extra installs Ray/DeepSpeed without OpenPI. For a GPU migration check, `tests/manual/check_pi05_parity.py --help` describes the reference repository and model assets needed to compare all gradient-bearing parameters. Use the same LIBERO environment settings as the training preset.
