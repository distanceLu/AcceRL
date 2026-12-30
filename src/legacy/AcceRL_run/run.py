"""Select the AcceRL policy backend without changing either implementation.

Examples:
    python -m accerl.legacy.AcceRL_run.run --backend pi05 --task-id 0
    python -m accerl.legacy.AcceRL_run.run --backend openvla --benchmark libero_spatial

The backend defaults to pi0.5. All unrecognized arguments are forwarded to the
selected backend's original command-line parser.
"""

from __future__ import annotations

import argparse
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--backend", choices=("pi05", "openvla"), default="pi05")
    launcher_args, backend_args = parser.parse_known_args()

    target = {
        "pi05": "accerl.legacy.AcceRL_run.ds_libero_ppo_pi05",
        "openvla": "accerl.legacy.AcceRL_run.ds_libero_ppo_discrete",
    }[launcher_args.backend]

    sys.argv = [target, *backend_args]
    runpy.run_module(target, run_name="__main__", alter_sys=True)


if __name__ == "__main__":
    main()
