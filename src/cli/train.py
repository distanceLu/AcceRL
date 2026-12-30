import argparse
import sys

from accerl.core.config import load_config
from accerl.core.interfaces import BackendSpec
from accerl.envs.libero import add_render_arguments


def main(argv=None):
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    pre.add_argument("--backend")
    selected, argv = pre.parse_known_args(argv)
    config = load_config(selected.config, selected.backend)
    backend = BackendSpec(config["factory"], {}).backend()
    parser = argparse.ArgumentParser(description="AcceRL asynchronous PPO")
    parser.add_argument("--libero-repo-dir", required=True)
    add_render_arguments(parser)
    parser.add_argument(
        "--benchmark",
        default="libero_spatial",
        choices=["libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90"],
    )
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episode-steps", type=int, default=300)
    parser.add_argument("--action-chunk-steps", type=int, default=1)
    parser.add_argument("--libero-hard-reset", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reset-timeout-seconds", type=float, default=60.0)
    parser.add_argument("--rollout-request-timeout-seconds", type=float, default=120.0)
    parser.add_argument("--replay-wait-timeout-seconds", type=float, default=180.0)

    parser.add_argument("--num-trainer-gpus", type=int, default=1)
    parser.add_argument("--num-inference-actors", type=int, default=1)
    parser.add_argument("--num-rollout-workers", type=int, default=1)
    parser.add_argument(
        "--rollout-python",
        default=sys.executable,
        help="Python executable used by LIBERO RolloutWorkerActor processes.",
    )
    parser.add_argument("--inference-batch", type=int, default=8)
    parser.add_argument("--inference-timeout-ms", type=int, default=10)
    parser.add_argument("--num-cpus", type=int, default=None)
    parser.add_argument("--object-store-memory-gb", type=float, default=0.0)
    parser.add_argument("--broadcast-group-name", default="pi05_policy_broadcast")

    parser.add_argument("--train-batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--rollout-local-buf", type=int, default=8)
    parser.add_argument("--replay-capacity", type=int, default=512)
    parser.add_argument(
        "--max-policy-lag",
        type=int,
        default=8,
        help="Discard trajectories containing samples older than this many policy versions; 0 disables filtering.",
    )
    parser.add_argument(
        "--max-sample-reuse",
        type=int,
        default=1,
        help="Maximum training selections per trajectory; 0 allows unlimited replay.",
    )
    parser.add_argument("--train-iters", type=int, default=1000)
    parser.add_argument("--policy-lr", type=float, default=1e-5)
    parser.add_argument("--value-lr", type=float, default=1e-4)
    parser.add_argument("--policy-warmup-steps", type=int, default=50)
    parser.add_argument("--value-warmup-steps", type=int, default=50)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine"], default="cosine")
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument(
        "--recompute-value",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Recompute current V(s) and bootstrap values before GAE.",
    )
    parser.add_argument("--use-bf16", action=argparse.BooleanOptionalAction, default=True)

    parser.add_argument("--exp-name", default="pi05_accerl_v1")
    parser.add_argument("--log-dir", default="runs/AcceRL_pi05")
    parser.add_argument("--ckpt-dir", default="checkpoints/AcceRL_pi05",
                        help="Checkpoint root. Each run saves under <benchmark>/task_<id>/<timestamp>.")
    parser.add_argument("--ckpt-every-steps", type=int, default=50)
    parser.add_argument("--log-every-steps", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")

    backend.add_arguments(parser)
    defaults = config.get("defaults", {})
    unknown = set(defaults) - {action.dest for action in parser._actions}
    if unknown:
        parser.error(f"Unknown configuration keys: {sorted(unknown)}")
    for action in parser._actions:
        if action.dest in defaults:
            action.required = False
    parser.set_defaults(**defaults)
    args = parser.parse_args(argv)
    from accerl.runtime.launcher import main as launch

    launch(args, BackendSpec(config["factory"], backend.options(args)))


if __name__ == "__main__":
    main()
