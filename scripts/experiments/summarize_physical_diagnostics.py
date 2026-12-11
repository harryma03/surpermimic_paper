#!/usr/bin/env python3
"""Summarize the frozen mechanism experiment from its shared window archives."""
import argparse
import csv
from collections import defaultdict
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "source/basic_loco_lib"))

from basic_loco_lib.envs.basic.surpermimic.diff.physical_diagnostics import (
    ARMS, COMMANDS, GROUPS, HORIZONS, METRICS, statistics,
)


def load(root, name):
    return json.loads((root / name).read_text())


def write_rows(root, name, rows):
    with (root / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize_windows(root, report):
    arrays = {source: np.load(root / entry["windows"]) for source, entry in report["sources"].items()}
    rows = defaultdict(list)
    anomaly = {}
    for h in HORIZONS:
        conditions = {s: a[f"h{h}_condition"][a[f"h{h}_valid"]] for s, a in arrays.items()}
        for arm in ARMS:
            values = {s: a[f"{arm}_h{h}"][a[f"h{h}_valid"]] for s, a in arrays.items()}
            anomaly[arm, h] = np.concatenate([v[conditions[s][:, 4] == 0, 0] for s, v in values.items()])
            for source in (*arrays, "pooled"):
                sources = list(arrays) if source == "pooled" else [source]
                x = np.concatenate([values[s] for s in sources])
                meta = np.concatenate([conditions[s] for s in sources])
                for pushed, push in enumerate(("no_push", "push")):
                    is_push = meta[:, 4] == pushed
                    base = dict(model=arm, horizon=h, source=source, push=push)
                    strata = {"state_error_breakdown": [("all", is_push)],
                              "delay_stratified_errors": [(d, is_push & (meta[:, 0] == i))
                                                          for i, d in zip((-1, 0, 1, 2), ("mixed", "0", "1", "2"))],
                              "command_stratified_errors": [(d, is_push & (meta[:, 1] == i))
                                                            for i, d in enumerate(COMMANDS)]
                              + [("mixed", is_push & (meta[:, 1] == -1)),
                                 ("unrecognized", is_push & (meta[:, 1] == -2))],
                              "terrain_stratified_errors": [
                                  (f"level={level};type={kind}", is_push & (meta[:, 2] == level) & (meta[:, 3] == kind))
                                  for level, kind in np.unique(meta[:, 2:4], axis=0)]}
                    for table, buckets in strata.items():
                        for label, mask in buckets:
                            selected = x[mask]
                            for k, metric in enumerate(METRICS):
                                rows[table].append(dict(**base, stratum=label, metric=metric,
                                                        **statistics(selected[:, k])))
    for array in arrays.values():
        array.close()
    for name, table in rows.items():
        write_rows(root, f"{name}.csv", table)
    return rows, anomaly


def weighted_row(rows, arm, horizon, source="pooled", stratum="all", push="no_push"):
    return next(row for row in rows if (row["model"], row["horizon"], row["source"],
                row["stratum"], row["metric"], row["push"]) ==
                (arm, horizon, source, stratum, "weighted_squared_error", push))


def render(root, rows, anomaly, equivalence, gradients):
    state = rows["state_error_breakdown"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7), layout="constrained")
    for axis, group in zip(axes.flat, GROUPS):
        for arm in ARMS:
            y = [r["mean"] if r["mean"] is not None else np.nan for r in state
                 if r["source"] == "pooled" and r["push"] == "no_push"
                 and r["metric"] == group and r["model"] == arm]
            axis.plot(HORIZONS, y, marker="o", label=arm)
        axis.set(title=group.replace("_", " "), xlabel="Prediction steps", xticks=HORIZONS)
        axis.set_ylabel("rad" if group in ("root_orientation", "leg_joint_position", "wheel_joint_position")
                        else "m" if group == "root_position"
                        else "m/s" if group == "root_linear_velocity" else "rad/s")
    axes[0, 0].legend()
    fig.savefig(root / "state_error_vs_horizon.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for arm in ARMS:
        y = [weighted_row(rows["delay_stratified_errors"], arm, 32, stratum=str(d))["mean"] for d in range(3)]
        axes[0].plot(range(3), y, marker="o", label=arm)
    axes[0].set(title="H32 without push by action delay", xlabel="Delay (steps)", xticks=(0, 1, 2),
                ylabel="Weighted squared error")
    axes[0].legend()
    matrix = np.array([[weighted_row(state, arm, 32, source=source)["mean"] for arm in ARMS] for source in ARMS],
                      dtype=float)
    image = axes[1].imshow(matrix)
    for i, j in np.ndindex(matrix.shape):
        if np.isfinite(matrix[i, j]):
            axes[1].text(j, i, f"{matrix[i, j]:.2f}", ha="center", va="center", color="white",
                         bbox=dict(facecolor="black", alpha=.55, linewidth=0, pad=2))
    axes[1].set(title="H32 without push on shared trajectories", xticks=range(4), yticks=range(4),
                xticklabels=ARMS, yticklabels=ARMS, xlabel="Model", ylabel="Trajectory source")
    fig.colorbar(image, ax=axes[1])
    fig.savefig(root / "delay_and_source_errors.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for arm in ARMS:
        for support, style in (("empirical_marginal", "-"), ("ood_stress", "--")):
            medians = [r["irrelevant_context_sensitivity"]["median"] for r in equivalence["records"]
                       if r["model"] == arm and r["support"] == support and "irrelevant_context_sensitivity" in r]
            ordered = sorted(m for m in medians if m is not None)
            if ordered:
                axes[0].plot(np.linspace(0, 1, len(ordered)), ordered, style, label=f"{arm} {support}")
        for h, style in ((1, "-"), (8, "--")):
            norms = [[r["multi_step_action_sensitivity"][str(h)]["mean"] for r in gradients["records"]
                      if r["model"] == arm and r["delay"] == d
                      and r["multi_step_action_sensitivity"][str(h)]["mean"] is not None] for d in range(3)]
            axes[1].plot(range(3), [np.mean(v) if v else np.nan for v in norms], style, marker="o", label=f"{arm} H{h}")
        values = anomaly[arm, 32]
        finite = np.sort(values[np.isfinite(values)])
        if len(finite):
            probability = np.arange(len(finite), 0, -1) / len(finite)
            axes[2].step(finite, probability, where="post", label=f"{arm}, nonfinite={len(values)-len(finite)}")
    axes[0].set(title="Task-input sensitivity by intervention", xlabel="Rank of cell median",
                ylabel="Weighted prediction change", yscale="symlog")
    axes[1].set(title="Initial raw-action gradient", xlabel="Delay (steps)", xticks=(0, 1, 2),
                ylabel="Jacobian Frobenius norm", yscale="symlog")
    axes[2].set(title="H32 error tail without push", xlabel="Weighted squared error",
                ylabel="Exceedance fraction", xscale="symlog", yscale="log")
    for axis in axes:
        if axis.get_legend_handles_labels()[0]:
            axis.legend(fontsize=7)
    fig.savefig(root / "sensitivity_and_error_tails.png", dpi=160)
    plt.close(fig)


def summary(root, report, rows, equivalence, gradients):
    state = rows["state_error_breakdown"]
    lines = ["# IROS Physical Input mechanism diagnosis", "",
             f"Single training seed. Evaluation seed {report['seed']}, "
             f"{report['num_envs']} environments × {report['steps']} steps per source.", "",
             "Shared valid windows. A terminal endpoint is included, and windows traversing reset are excluded. "
             "Delay, actual command and terrain changes are marked as mixed. Terrain type is the simulator terrain column ID.", "",
             "| Model | H1 no-push mean | H8 | H16 | H32 | H32 valid / nonfinite | H32 push mean / count |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    fmt = lambda v: f"{v:.6g}" if v is not None else "—"
    for arm in ARMS:
        data = [weighted_row(state, arm, h) for h in HORIZONS]
        push = weighted_row(state, arm, 32, push="push")
        lines.append(f"| {arm} | " + " | ".join(fmt(r["mean"]) for r in data) +
                     f" | {data[-1]['samples']} / {data[-1]['nonfinite']} | {fmt(push['mean'])} / {push['samples']} |")
    lines += ["", "## H32 no-push weighted error by state group", "",
              "Each entry is the mean additive contribution to the original loss.", "",
              "| State group | A | B | C | D |", "|---|---:|---:|---:|---:|"]
    for group in GROUPS:
        contributions = [r["mean"] for r in state if r["horizon"] == 32 and r["source"] == "pooled"
                         and r["push"] == "no_push" and r["metric"] == group + "_weighted_contribution"]
        lines.append(f"| {group.replace('_', ' ')} | " + " | ".join(fmt(v) for v in contributions) + " |")
    lines += ["", "Quantiles and means are finite-only. The denominator and nonfinite count are retained for every metric.",
              "Standard RMSE is computed over coordinates within each window endpoint; orientation uses SO(3) geodesic angle.",
              "Weighted contributions sum to the unchanged legacy weighted squared error.",
              "Push windows include independently sampled kick magnitude for factorized models.", "",
              "## Controller and model gradients", "",
              f"Simulator versus applied-action resolver max-coordinate error has mean "
              f"{fmt(equivalence['simulator_controller_consistency']['mean'])} over "
              f"{equivalence['simulator_controller_consistency']['samples']} non-terminal simulator steps.", "",
              "| Model | Delay>0 immediate raw Jacobian norm, max cell mean | H8 initial-action Jacobian norm, min–max cell mean |",
              "|---|---:|---:|"]
    for arm in ARMS:
        delayed = [r for r in gradients["records"] if r["model"] == arm and r["delay"] > 0]
        immediate = [r["spurious_current_action_gradient_norm"]["mean"] for r in delayed]
        future = [r["multi_step_action_sensitivity"]["8"]["mean"] for r in delayed]
        immediate, future = ([v for v in values if v is not None] for values in (immediate, future))
        lines.append(f"| {arm} | {fmt(max(immediate, default=None))} | "
                     f"{fmt(min(future, default=None))}–{fmt(max(future, default=None))} |")
    lines += ["", "## Action-equivalent interventions", "",
              "The table shows the largest cell mean over changed interventions with a verified applied action.", "",
              "| Model | Empirical inactive action | Empirical task context | OOD inactive action | OOD task context |",
              "|---|---:|---:|---:|---:|"]
    for arm in ARMS:
        cells = []
        for support in ("empirical_marginal", "ood_stress"):
            for metric in ("equivalent_action_prediction_error", "irrelevant_context_sensitivity"):
                means = [r[metric]["mean"] for r in equivalence["records"]
                         if r["model"] == arm and r["support"] == support and metric in r
                         and r[metric]["mean"] is not None]
                cells.append(fmt(max(means, default=None)))
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    lines += ["", "Empirical interventions substitute observed coordinates from the same-delay donor pool. "
              "Conditional support of the hybrid state/history is unverified. Changed and failed-equivalence counts are retained.",
              "", gradients["simulator_comparison"],
              "The existing action-response validation uses reset and prefix replay. "
              "It declares that solver-internal state is not restored, so it does not qualify for the full-state finite-difference comparison.",
              "No simulator Jacobian or similarity plot is produced.", "",
              "These are single-seed mechanism results. No significance inference is performed."]
    (root / "diagnostic_summary.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("diagnostic_dir", type=Path)
    root = parser.parse_args().diagnostic_dir
    report = load(root, "matched_evaluation_extended.json")
    rows, anomaly = summarize_windows(root, report)
    equivalence = load(root, "action_equivalence.json")
    gradients = load(root, "gradient_diagnostics.json")
    render(root, rows, anomaly, equivalence, gradients)
    summary(root, report, rows, equivalence, gradients)


if __name__ == "__main__":
    main()
