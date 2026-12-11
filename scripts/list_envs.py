"""List registered project tasks without starting a simulator."""

import argparse
from importlib import import_module
from pathlib import Path
import sys

import gymnasium as gym
from prettytable import PrettyTable

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source/basic_loco_lib"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-module", action="append", default=[], metavar="MODULE",
                        help="Import a Python module that registers tasks (repeatable).")
    parser.add_argument("--algorithm", choices=("ppo", "wm"), help="Show only tasks for this runner.")
    args = parser.parse_args()

    existing = set(gym.registry)
    import basic_loco_lib.tasks  # noqa: F401

    for module in args.task_module:
        import_module(module)

    task_ids = gym.registry.keys() - existing
    table = PrettyTable(["Task ID", "Runner", "Environment", "Config"])
    table.align = "l"
    for task_id in sorted(task_ids):
        spec = gym.spec(task_id)
        runners = []
        if spec.kwargs.get("rsl_rl_cfg_entry_point"):
            runners.append("ppo")
        if spec.kwargs.get("wm_cfg_entry_point") and spec.kwargs.get("wm_learner_entry_point"):
            runners.append("wm")
        if not runners or (args.algorithm and args.algorithm not in runners):
            continue
        table.add_row([task_id, ", ".join(runners), spec.entry_point, spec.kwargs.get("env_cfg_entry_point")])

    print(table)


if __name__ == "__main__":
    main()
