"""Summarize paired IROS experiment runs from TensorBoard scalars."""
import argparse
import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import t as student_t
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


GROUPS = ("legacy_monolithic", "physical_monolithic", "legacy_factorized", "physical_factorized")
CONTROL = ("Eval/normalized_reward", "Eval/linear_velocity_mae_x", "Eval/linear_velocity_mae_y",
           "Eval/yaw_rate_mae", "Eval/failures_per_1000_steps", "Eval/terrain_level", "Eval/action_rate")
WM = tuple(f"WM/heldout_error_{h}step" for h in (1, 8, 16, 32))
DATA = ("Data/real_sim_steps", "Data/imagination_steps", "Data/wm_optimizer_steps",
        "Data/actor_optimizer_steps", "Data/critic_optimizer_steps")
PROFILE = ("Perf/collection_ms", "Perf/wm_update_ms", "Perf/imagination_forward_ms",
           "Perf/actor_backward_ms", "Perf/critic_update_ms", "Perf/iteration_ms",
           "Perf/total_training_seconds", "Perf/peak_gpu_memory_mb", *DATA)
EVENTS = ("WM/push_fraction", "WM/model_valid_fraction", "WM/valid_window_fraction",
          "WM/valid_steps_per_window", "WM/push_step_prediction_error", "WM/non_push_step_prediction_error",
          "WM/push_step_reward_error", "WM/non_push_step_reward_error")


def write_csv(path, rows, keys):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_run(path):
    events = EventAccumulator(str(path), size_guidance={"scalars": 0})
    events.Reload()
    available = set(events.Tags()["scalars"])
    # The last event for a step wins after interrupted/restarted runs.
    return {key: {e.step: e.value for e in events.Scalars(key) if math.isfinite(e.value)}
            for key in (*CONTROL, *WM, *PROFILE, *EVENTS) if key in available}


def target_step(values, threshold, window, sustain):
    """Require consecutive rolling means above the registered threshold."""
    steps = sorted(values)
    if len(steps) < window:
        return None
    vals = np.asarray([values[step] for step in steps])
    moving = np.convolve(vals, np.ones(window)/window, mode="valid")
    streak = 0
    for i, average in enumerate(moving):
        j = i + window - 1
        consecutive = steps[j]-steps[i] == window-1
        if i and steps[j]-steps[j-1] != 1:
            streak = 0
        streak = streak + 1 if consecutive and average >= threshold else 0
        if streak >= sustain:
            return steps[j]
    return None


def summarize(args):
    groups = {}
    manifests = {}
    for group in GROUPS:
        for path in sorted((args.root/group).glob("seed_*")):
            if not list(path.glob("events.out*")):
                continue
            seed = int(path.name.removeprefix("seed_"))
            if (path/"comparison.json").is_file():
                manifest = json.loads((path/"comparison.json").read_text())
                if (manifest["wm_input_mode"], manifest["wm_event_mode"]) != tuple(group.split("_")):
                    raise ValueError(f"Group label disagrees with resolved configuration in {path}")
                matched = {key: value for key, value in manifest.items()
                           if key not in ("wm_input_mode", "wm_event_mode", "event_reward_timing")}
                if seed in manifests and manifests[seed] != matched:
                    raise ValueError(f"Paired seed {seed} differs outside the experimental factors")
                manifests[seed] = matched
            scalars = read_run(path)
            if scalars.get(CONTROL[0]):
                groups[group, seed] = scalars
    if not groups:
        raise ValueError(f"No experiment training metrics under {args.root}")
    args.output.mkdir(parents=True, exist_ok=True)
    target, aggregate, caption = [], {}, []
    for (group, seed), data in groups.items():
        rewards = data[CONTROL[0]]
        last = max(rewards)
        step = target_step(rewards, args.reward_target, args.target_window, args.target_sustain)
        target.append(dict(group=group, seed=seed, reached=step is not None, iteration=step,
                           seconds=data.get(PROFILE[6], {}).get(step),
                           steps=data.get(DATA[0], {}).get(step), last_iteration=last,
                           last_seconds=data.get(PROFILE[6], {}).get(last),
                           last_steps=data.get(DATA[0], {}).get(last)))
        for metric, series in data.items():
            tail = [value for k, value in series.items() if last-args.tail < k <= last]
            if tail:
                value = series[max(series)] if metric in (*DATA, PROFILE[6], PROFILE[7]) else float(np.mean(tail))
                aggregate[group, seed, metric] = value
                caption.append(dict(group=group, seed=seed, metric=metric, value=value,
                                    last_iteration=last, samples=len(tail)))
    write_csv(args.output/"time_to_target.csv", target, list(target[0]))
    for file, metrics in (("control_performance", CONTROL), ("wm_prediction_errors", WM+EVENTS),
                          ("profiling_breakdown", PROFILE)):
        write_csv(args.output/f"{file}.csv", [row for row in caption if row["metric"] in metrics],
                  ["group", "seed", "metric", "value", "last_iteration", "samples"])
    if args.matched:
        rows = []
        frozen_control = []
        for path in args.matched:
            report = json.loads(path.read_text())
            for source, entry in report["sources"].items():
                for metric, value in entry["control"].items():
                    frozen_control.append(dict(seed=report["seed"], source=source, metric=metric,
                                               value=value, real_sim_steps=entry["real_sim_steps"]))
                for model, horizons in entry["models"].items():
                    for horizon, buckets in horizons.items():
                        for bucket, values in buckets.items():
                            rows.append(dict(seed=report["seed"], source=source, model=model, horizon=horizon,
                                             bucket=bucket, **values))
        write_csv(args.output/"frozen_control_performance.csv", frozen_control,
                  ["seed", "source", "metric", "value", "real_sim_steps"])
        write_csv(args.output/"wm_matched_errors.csv", rows,
                  ["seed", "source", "model", "horizon", "bucket", "samples", "state_error", "reward_error",
                   "state_nonfinite_samples", "reward_nonfinite_samples"])
    for row in target:
        if row["seconds"] is not None:
            aggregate[row["group"], row["seed"], "time_to_target_seconds"] = row["seconds"]
    effects = []
    seeds = sorted({seed for _, seed in groups})
    for metric in (*CONTROL, *WM, "time_to_target_seconds"):
        per_effect = [[], [], []]
        for seed in seeds:
            if not all((group, seed, metric) in aggregate for group in GROUPS):
                continue
            if metric != "time_to_target_seconds":
                end = {max(groups[group, seed][CONTROL[0]]) for group in GROUPS}
                budgets = {aggregate.get((group, seed, DATA[0])) for group in GROUPS}
                if len(end) != 1 or len(budgets) != 1 or None in budgets:
                    continue
            a, b, c, d = [aggregate[group, seed, metric] for group in GROUPS]
            for values, effect in zip(per_effect, (((b-a)+(d-c))/2, ((c-a)+(d-b))/2, d-b-c+a)):
                values.append(effect)
        for name, values in zip(("physical", "event", "interaction"), per_effect):
            n = len(values)
            avg = float(np.mean(values)) if n else None
            std = float(np.std(values, ddof=1)) if n > 1 else None
            half = float(student_t.ppf(.975, n-1)*std/math.sqrt(n)) if n > 1 else None
            effects.append(dict(metric=metric, effect=name, pairs=n, mean=avg, std=std,
                                ci95_low=avg-half if half is not None else None,
                                ci95_high=avg+half if half is not None else None,
                                preference=("higher" if metric in (CONTROL[0], CONTROL[5]) else "lower")))
    write_csv(args.output/"factorial_effects.csv", effects, list(effects[0]))
    for file, axis, xlabel in (("training_curves", None, "Iteration"),
                                ("sample_efficiency", DATA[0], "Real simulator transitions")):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        for i, group in enumerate(GROUPS):
            first = True
            for (run_group, seed), data in groups.items():
                if run_group != group:
                    continue
                points = sorted(data[CONTROL[0]].items())
                x = [step if axis is None else data.get(axis, {}).get(step, float("nan")) for step, _ in points]
                y = [value for _, value in points]
                smoothing = min(100, len(y))
                ax.plot(x[smoothing-1:], np.convolve(y, np.ones(smoothing)/smoothing, mode="valid"),
                        color=f"C{i}", alpha=.75, label=group if first else None)
                first = False
        ax.set(xlabel=xlabel, ylabel="Normalized collection reward")
        ax.axhline(args.reward_target, color="grey", linestyle="--", linewidth=1)
        ax.legend()
        fig.savefig(args.output/f"{file}.png", dpi=160)
        plt.close(fig)
    (args.output/"experiment_summary.json").write_text(json.dumps({
        "target": dict(threshold=args.reward_target, rolling_window=args.target_window, consecutive=args.target_sustain),
        "tail_iterations": args.tail, "time_to_target": target, "effects": effects,
        "run_count": len(groups), "missing_groups_by_seed": {
            seed: [group for group in GROUPS if (group,seed) not in groups] for seed in seeds},
    }, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("logs/iros_exp3"))
    parser.add_argument("--output", type=Path, default=Path("logs/iros_exp3/analysis"))
    parser.add_argument("--reward-target", type=float, default=.45)
    parser.add_argument("--target-window", type=int, default=100)
    parser.add_argument("--target-sustain", type=int, default=50)
    parser.add_argument("--tail", type=int, default=500)
    parser.add_argument("--matched", type=Path, action="append", default=[])
    args = parser.parse_args()
    if min(args.target_window, args.target_sustain, args.tail) < 1:
        parser.error("Windows and tail must be positive")
    summarize(args)


if __name__ == "__main__":
    main()
