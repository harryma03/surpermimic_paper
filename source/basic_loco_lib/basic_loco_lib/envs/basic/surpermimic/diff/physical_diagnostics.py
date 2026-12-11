"""Shared frozen-trajectory diagnostics, with per-source CPU archives."""
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import torch

from basic_loco_lib.algo.surpermimic.geometry import unflatten_state
from .matched_evaluation import score_windows
from .physical_probes import GROUPS, action_equivalence, dynamics_jacobians


HORIZONS = (1, 8, 16, 32)
ARMS = ("A", "B", "C", "D")
COMMANDS = ("forward", "backward", "left", "right", "positive_yaw", "negative_yaw", "combined")
TARGETS = ((.8, 0, 0), (-.8, 0, 0), (0, .4, 0), (0, -.4, 0), (0, 0, .8), (0, 0, -.8), (.6, .2, .5))
WEIGHTED = ((0, 3), (3, 12), (12, 15), (15, 18), (18, 30), (30, 34), (34, 46), (46, 50))
METRICS = ("weighted_squared_error", *GROUPS, *(f"{k}_weighted_contribution" for k in GROUPS))


def error_columns(model, predicted, observed, total):
    p, r, v, w, q, qd = (a - b for a, b in zip(predicted, observed))
    relative = observed[1].transpose(-1, -2) @ predicted[1]
    sin = .5 * torch.stack((relative[..., 2, 1] - relative[..., 1, 2],
                            relative[..., 0, 2] - relative[..., 2, 0],
                            relative[..., 1, 0] - relative[..., 0, 1]), -1).norm(dim=-1)
    cos = (relative.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) * .5
    rotation = torch.atan2(sin, cos)
    rotation = torch.where(r.isfinite().all((-2, -1)), rotation, torch.nan)
    wheel = q[..., 12:]
    physical = (p, v, w, q[..., :12], torch.atan2(wheel.sin(), wheel.cos()), qd[..., :12], qd[..., 12:])
    rmse = [part.square().mean(-1).sqrt() for part in physical]
    weighted = model.weighted_sq_error(predicted, observed)
    contributions = [weighted[..., i:j].sum(-1) / weighted.shape[-1] for i, j in WEIGHTED]
    return torch.stack((total, rmse[0], rotation, *rmse[1:], *contributions), -1)


def statistics(values):
    values = np.asarray(values, dtype=np.float64)
    finite = values[np.isfinite(values)]
    percentiles = np.percentile(finite, (50, 90, 99)).tolist() if finite.size else [None] * 3
    return dict(samples=int(values.size), finite_samples=int(finite.size),
                nonfinite=int(values.size - finite.size), mean=float(finite.mean()) if finite.size else None,
                median=percentiles[0], p90=percentiles[1], p99=percentiles[2])


def classify(values):
    first = values[:, :1]
    return torch.where((values == first).all(-1), first[:, 0], -1)


def window_metadata(window, horizon):
    context = window["xi"][:, :horizon]
    commands = context[..., :3]
    distance = (commands[:, :, None] - commands.new_tensor(TARGETS)).abs().amax(-1)
    ids = torch.where(distance.amin(-1) < 1e-5, distance.argmin(-1), -2)
    command = classify(ids)
    stable = (commands - commands[:, :1]).abs().amax((1, 2)) < 1e-5
    command = torch.where(stable, command, -1)
    terrain = window["terrain"][:, :horizon]
    return torch.stack((classify(context[..., 35].long()), command,
                        classify(terrain[..., 0]), classify(terrain[..., 1]),
                        window["push_mask"][:, :horizon].any(-1).long(),
                        window["done"][:, horizon - 1].long()), -1)


def json_write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class PhysicalDiagnostics:
    def __init__(self, args, mdp, models):
        self.args, self.mdp = args, mdp
        self.output = Path(args.log_dir)
        self.models = dict(zip(ARMS, models.items()))
        expected = (("legacy", "monolithic"), ("physical", "monolithic"),
                    ("legacy", "factorized"), ("physical", "factorized"))
        observed = [(wm.input_mode, mode) for _, (wm, _, mode, _) in self.models.values()]
        if list(expected) != observed or not all(push for _, (_, _, _, push) in self.models.values()):
            raise ValueError(f"Expected A/B/C/D with natural push enabled, received {observed}")
        if not mdp.ppo_alignment or mdp.action_filter_offset is None:
            raise ValueError("Diagnostics require the PPO-aligned, filtered controller schema")
        self.controller_errors = []
        self.controller_missing = 0
        self.rng = torch.Generator().manual_seed(args.seed)
        self.equivalence = []
        self.gradients = []
        self.sources = {}
        self.tensor_versions = [(tensor, tensor._version) for _, (wm, actor, _, _) in self.models.values()
                                for module in (wm, actor) for tensor in module.state_dict(keep_vars=True).values()]
        self.device = str(next(self.models["A"][1][0].parameters()).device)

    def observe_controller(self, row, executed):
        done = row["done"]
        action = self.mdp.applied_action(row["xi"], row["a"])
        self.controller_errors.append((action[~done] - executed[~done]).abs().amax(-1).numpy())
        self.controller_missing += int(done.sum())

    def score_source(self, source, transitions, control):
        label = next(arm for arm, (path, _) in self.models.items() if path == source)
        device = next(self.models["A"][1][0].parameters()).device
        steps, envs = len(transitions), self.args.num_envs
        size = steps // 32 * 32
        window = {}
        for key in transitions[0]:
            values = torch.stack([row[key] for row in transitions[:size]])
            window[key] = values.reshape(-1, 32, *values.shape[1:]).transpose(1, 2).flatten(0, 1)
        archive = {"metrics": np.asarray(METRICS), "window_start_step": np.arange(size // 32).repeat(envs) * 32,
                   "env_index": np.tile(np.arange(envs), size // 32),
                   "metadata_columns": np.asarray(("delay", "command", "terrain_level", "terrain_type",
                                                   "push", "terminal_endpoint"))}
        for h in HORIZONS:
            archive[f"h{h}_condition"] = window_metadata(window, h).numpy()
            archive[f"h{h}_valid"] = ~window["done"][:, :h - 1].any(-1).numpy()
        for arm, (_, (model, _, mode, push)) in self.models.items():
            model.requires_grad_(False)
            record = defaultdict(list)
            for begin in range(0, len(window["a"]), self.args.diagnostic_batch):
                batch = {k: v[begin:begin + self.args.diagnostic_batch].to(device) for k, v in window.items()}

                def observe(h, predicted, observed, alive, pushed, error):
                    end = begin + len(alive)
                    if not np.array_equal(alive.cpu().numpy(), archive[f"h{h}_valid"][begin:end]):
                        raise RuntimeError("Expected a model-independent window mask")
                    if not np.array_equal(pushed.cpu().numpy(), archive[f"h{h}_condition"][begin:end, 4]):
                        raise RuntimeError("Push mask differs from the archived simulator events")
                    record[h].append(error_columns(model, predicted, observed, error).cpu().numpy())

                score_windows(model, self.mdp, batch, event_mode=mode, push_enabled=push,
                              seed=self.args.seed + begin, observe=observe)
            for h in HORIZONS:
                archive[f"{arm}_h{h}"] = np.concatenate(record[h])
        name = f"windows_{label}.npz"
        np.savez_compressed(self.output / name, **archive)
        self.sources[label] = dict(checkpoint=source, control=control, windows=name,
                                   real_sim_steps=steps * envs, unscored_tail_steps=(steps - size) * envs)
        self.probe_source(label, window, device)
        print(f"Frozen source {label}: saved {len(window['a'])} shared windows", flush=True)

    def probe_source(self, source, window, device):
        width = 8
        # Keep the complete no-push prefix so multi-step derivatives do not cross resets.
        eligible = ~(window["done"].unfold(1, width, 1).any(-1) |
                     window["push_mask"].unfold(1, width, 1).any(-1))
        delays = window["xi"][..., 35].unfold(1, width, 1)
        stable_delay = (delays == delays[..., :1]).all(-1)
        for delay in (0, 1, 2):
            positions = (eligible & stable_delay & (delays[..., 0] == delay)).nonzero()
            if not len(positions):
                continue
            order = torch.randperm(len(positions), generator=self.rng)
            count = min(self.args.diagnostic_samples, len(positions))
            selected = positions[order[:count]]
            donors = positions[order.roll(-count)[:count]]
            rows, start = selected.unbind(-1)
            cols = start[:, None] + torch.arange(width)
            sample = {key: window[key][rows[:, None], cols].to(device) for key in ("s", "a", "xi")}
            sample["a"] = window["actor_raw"][rows[:, None], cols].to(device)
            donor_a = window["actor_raw"][donors[:, 0], donors[:, 1]].to(device)
            donor_c = window["xi"][donors[:, 0], donors[:, 1]].to(device)
            for arm, (_, (model, _, _, _)) in self.models.items():
                state = unflatten_state(sample["s"][:, 0])
                action, context = sample["a"][:, 0], sample["xi"][:, 0]
                for support, intervention, changed, applied, prediction in action_equivalence(
                        model, self.mdp, state, action, context, donor_a, donor_c, delay):
                    same = torch.isfinite(applied) & (applied <= 1e-6)
                    tested = same & changed
                    self.equivalence.append(dict(
                        source=source, model=arm, delay=delay, support=support, intervention=intervention,
                        unchanged=int((~changed).sum()), failed_equivalence=int((~same).sum()),
                        applied_action_consistency_error=statistics(applied.cpu().numpy()),
                        **{("equivalent_action_prediction_error" if intervention in
                            {"inactive_history", "inactive_raw_history", "pending_current"}
                            else "irrelevant_context_sensitivity"): statistics(prediction[tested].cpu().numpy())},
                    ))
                horizon, learned, controller = dynamics_jacobians(model, self.mdp, sample)
                raw, prev, history = horizon[1]
                effective = learned if delay == 0 else history[..., (delay - 1) * 16:delay * 16]
                norm = lambda value: statistics(value.flatten(1).norm(dim=-1).cpu().numpy())
                raw_controller, prev_controller, history_controller = controller
                clip, queued, applied = raw_controller.split(16, dim=1)
                prev_queued, prev_applied = prev_controller[:, 16:].split(16, dim=1)
                self.gradients.append(dict(
                    source=source, model=arm, delay=delay,
                    action_at_clip_boundary=int((action.abs() == 10).sum()),
                    actor_action_outside_clip=int((action.abs() > 10).sum()),
                    spurious_current_action_gradient_norm=norm(raw) if delay else None,
                    current_raw_action_gradient_norm=norm(raw), previous_raw_action_gradient_norm=norm(prev),
                    previous_filtered_queue_gradient_norm=norm(history),
                    applied_action_gradient_norm=norm(effective),
                    applied_action_probe="filtered_current_channel" if delay == 0 else f"selected_prior_queue_slot_{delay}",
                    learned_action_channel="applied_action" if model.input_mode == "physical" else "queued_action",
                    learned_action_channel_gradient_norm=norm(learned),
                    controller=dict(clip_raw=norm(clip), filter_raw=norm(queued), filter_previous=norm(prev_queued),
                                    applied_raw=norm(applied), applied_previous=norm(prev_applied),
                                    gather_previous_filtered_queue=norm(history_controller[:, 32:])),
                    factorization_residual=norm(raw - learned @ (applied if model.input_mode == "physical" else queued)),
                    gradient_norm_by_state_group={name: dict(current_raw=norm(raw[:, part]),
                        previous_raw=norm(prev[:, part]), previous_filtered_queue=norm(history[:, part]),
                        learned_action_channel=norm(learned[:, part]), applied_action=norm(effective[:, part]))
                        for name, part in GROUPS.items()},
                    multi_step_action_sensitivity={str(h): norm(parts[0]) for h, parts in horizon.items()},
                    jacobian_archive=self.save_jacobians(source, arm, delay, selected, horizon, learned, controller),
                ))

    def save_jacobians(self, source, arm, delay, selected, horizon, learned, controller):
        folder = self.output / "jacobians"
        folder.mkdir(exist_ok=True)
        name = f"{source}_{arm}_delay{delay}.npz"
        values = {f"next_h{h}_initial_raw": parts[0].cpu().numpy() for h, parts in horizon.items()}
        np.savez_compressed(folder / name, **values, window_row_and_offset=selected.numpy(),
                            next_h1_previous_raw=horizon[1][1].cpu().numpy(),
                            next_h1_previous_filtered_queue=horizon[1][2].cpu().numpy(), learned=learned.cpu().numpy(),
                            controller_raw=controller[0].cpu().numpy(), controller_previous=controller[1].cpu().numpy(),
                            controller_previous_filtered_queue=controller[2].cpu().numpy())
        return f"jacobians/{name}"

    def finish(self):
        if any(tensor._version != version for tensor, version in self.tensor_versions):
            raise RuntimeError("A model parameter or buffer changed during frozen evaluation")
        controller = statistics(np.concatenate(self.controller_errors))
        json_write(self.output / "action_equivalence.json", dict(
            simulator_controller_consistency=controller, excluded_terminal_transitions=self.controller_missing,
            prediction_delta="sqrt of original weighted squared error",
            empirical_marginal="Same-delay observed donor coordinates; joint conditional support unverified.",
            ood_stress="Extreme substitutions outside the observed local context.", records=self.equivalence))
        json_write(self.output / "gradient_diagnostics.json", dict(
            state_coordinates="World p,v,w; local SO(3) tangent in rad; joint q,qd. Mixed-unit norms.",
            multi_step_protocol="Fixed subsequent raw actions and midpoint command/gait randomness; no kicks.",
            simulator_comparison="Unavailable: no qualified full Warp solver/controller/event/RNG restoration.",
            records=self.gradients))
        return dict(task=self.args.task, seed=self.args.seed, training_seeds=1, horizons=HORIZONS,
                    num_envs=self.args.num_envs, steps=self.args.steps, sources=self.sources, device=self.device,
                    checked_frozen_parameter_and_buffer_versions=True,
                    protocol="Frozen policies, weights and normalizers; recorded actions/pre-step context; no future state inputs; independent sampled push for factorized models",
                    window_stride=32, end_terminal_valid=True, simulator_push_enabled=True,
                    command_labels=COMMANDS, condition_codes={"mixed": -1, "unrecognized_command": -2})
