"""Print the resolved environment and agent configuration without training."""

import argparse
from contextlib import redirect_stdout
from importlib import import_module
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "source/basic_loco_lib"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--algorithm", choices=("ppo", "wm"), required=True)
    parser.add_argument("--mode", choices=("train", "play"), default="train")
    parser.add_argument("--task", help="Gym task ID; WM can infer it from --checkpoint")
    parser.add_argument("--task-module", action="append", default=[], metavar="MODULE")
    args, overrides = parser.parse_known_args()
    with redirect_stdout(sys.stderr):
        if args.algorithm == "wm":
            from velocity_wm import main as wm_main

            cli = [args.mode, "--inspect-config"]
            if args.task:
                cli += ["--task", args.task]
            for module in args.task_module:
                cli += ["--task-module", module]
            report = wm_main(cli + overrides)
        else:
            if not args.task:
                parser.error("--task is required for PPO")
            import basic_loco_lib.tasks  # noqa: F401
            from isaaclab_tasks.utils.hydra import resolve_task_config

            for module in args.task_module:
                import_module(module)
            env_cfg, agent_cfg = resolve_task_config(
                args.task, "rsl_rl_cfg_entry_point", play_mode=args.mode == "play", overrides=overrides,
            )
            report = {
                "task": args.task, "algorithm": "ppo", "mode": args.mode,
                "environment": env_cfg.to_dict(), "agent": agent_cfg.to_dict(),
            }
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
