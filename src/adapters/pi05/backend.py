import argparse
from pathlib import Path
from dataclasses import asdict

from accerl.adapters.pi05.adapter import Pi05AcceRLConfig, create_adapter, prepare_one_obs, postprocess_action_chunk

LOSS_OPTIONS = ("clip_eps", "value_coef", "entropy_coef", "kl_coef", "log_ratio_clip", "path_logprob_reduce")


def add_arguments(parser):
    parser.add_argument(
        "--checkpoint-path",
        required=True,
    )
    parser.add_argument("--lora-adapter-path", default=None)
    parser.add_argument("--init-trainable-ckpt", default=None, help="Initialize actor/critic trainable parameters from an AcceRL checkpoint; start a new optimizer.")
    parser.add_argument("--reference-dir", required=True)
    parser.add_argument("--assets-dir", required=True)
    parser.add_argument("--train-config-name", default="pi05_libero")
    parser.add_argument(
        "--checkpoint-uses-extra-delta-transform",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Whether this checkpoint was trained with the additional LIBERO delta-action transform. "
            "The default asset_pi05/pytorch checkpoint uses the standard openpi convention (False)."
        ),
    )

    parser.add_argument("--num-denoise-steps", type=int, default=10)
    parser.add_argument(
        "--sample-method",
        choices=["flow_noise"],
        default="flow_noise",
        help="PPO uses flow_noise; deterministic evaluation automatically uses flow_ode.",
    )
    parser.add_argument("--noise-level", type=float, default=0.5)
    parser.add_argument(
        "--compute-dtype",
        choices=["bfloat16", "float16", "float32"],
        default="bfloat16",
    )
    parser.add_argument(
        "--trainable-scope",
        choices=["rl_heads_only", "lora_and_heads", "action_expert_and_heads", "full_model"],
        default="action_expert_and_heads",
    )

    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--entropy-coef", type=float, default=0.0)
    parser.add_argument("--kl-coef", type=float, default=0.01)
    parser.add_argument("--path-logprob-reduce", choices=["mean", "sum"], default="sum")
    parser.add_argument("--log-ratio-clip", type=float, default=20.0)

def model_options(args):
    cfg = Pi05AcceRLConfig(
        checkpoint_path=args.checkpoint_path,
        lora_adapter_path=args.lora_adapter_path,
        reference_dir=args.reference_dir,
        assets_dir=args.assets_dir,
        libero_repo_dir=args.libero_repo_dir,
        checkpoint_uses_extra_delta_transform=args.checkpoint_uses_extra_delta_transform,
        train_config_name=args.train_config_name,
        num_denoise_steps=args.num_denoise_steps,
        sample_method=args.sample_method,
        noise_level=args.noise_level,
        compute_dtype=args.compute_dtype,
        trainable_scope=args.trainable_scope,
        action_chunk_steps=args.action_chunk_steps,
        init_trainable_ckpt=args.init_trainable_ckpt,
    )
    cfg.validate()
    if args.kl_coef < 0:
        raise ValueError("kl_coef must be non-negative")
    return {"model": asdict(cfg), "loss": {key: getattr(args, key) for key in LOSS_OPTIONS}}



class PolicyIO:
    def __init__(self, adapter):
        self.adapter = adapter

    def encode(self, observation, prompt):
        return prepare_one_obs(self.adapter, observation, prompt)

    def decode(self, action, observation, horizon):
        return postprocess_action_chunk(self.adapter, action, observation, horizon)


class Factory:
    add_arguments = staticmethod(add_arguments)
    options = staticmethod(model_options)

    def build_io(self, options):
        return PolicyIO(create_adapter(Pi05AcceRLConfig(**options["model"]), device="cpu"))

    def build_policy(self, options, role, device):
        from accerl.adapters.pi05.policy import Pi05Policy

        model = dict(options["model"])
        if role == "eval":
            model["init_trainable_ckpt"] = None
        return Pi05Policy(Pi05AcceRLConfig(**model), device, options["loss"])

    def legacy_eval_options(self, args, label, checkpoints):
        initial_path = args.accerl_init_ckpt if label == "accerl" else Path(checkpoints[label])
        cfg = Pi05AcceRLConfig(
            checkpoint_path=str(initial_path),
            reference_dir=str(args.assets_dir / "physical-intelligence/libero"),
            assets_dir=str(args.assets_dir),
            libero_repo_dir=str(args.libero_repo_dir),
            checkpoint_uses_extra_delta_transform=False,
            num_denoise_steps=args.num_denoise_steps,
            action_chunk_steps=args.execute_horizon,
            trainable_scope=args.accerl_trainable_scope,
        )
        return {"model": asdict(cfg), "loss": {}}

    baseline_labels = ("pi05_base", "pi05_libero")

    def baseline_path(self, args, label):
        return {"pi05_base": args.base_ckpt, "pi05_libero": args.libero_ckpt}[label]

    def add_eval_arguments(self, parser):
        weights = Path("/mnt/data1/lcx1/env_pi/weights")
        parser.add_argument("--base-ckpt", type=Path, default=weights / "pi05_base_pt/model.safetensors")
        parser.add_argument("--libero-ckpt", type=Path, default=weights / "pi05_libero_pt/model.safetensors")
        parser.add_argument("--accerl-init-ckpt", type=Path, default=weights / "pi05_libero_pt/model.safetensors")
        parser.add_argument("--accerl-trainable-scope", choices=["action_expert_and_heads", "rl_heads_only", "full_model"],
                            default="action_expert_and_heads")
        parser.add_argument("--assets-dir", type=Path, default=weights / "pi05_libero_pt/assets")
        parser.add_argument("--num-denoise-steps", type=int, default=10)
