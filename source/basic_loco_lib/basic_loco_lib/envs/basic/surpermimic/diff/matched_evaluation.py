"""Paired prediction on fresh simulator trajectories with a shared test mask."""
from collections import defaultdict
from copy import copy
from dataclasses import replace
from pathlib import Path

import torch

from basic_loco_lib.algo.surpermimic.geometry import unflatten_state
from .ppo_context import apply_push


@torch.no_grad()
def score_windows(model, mdp, window, *, event_mode, push_enabled, seed, observe=None):
    """Use recorded actions/context; draw fresh kicks from a private RNG."""
    generator = torch.Generator(device=window["a"].device).manual_seed(seed)
    state = unflatten_state(window["s"][:, 0])
    alive = torch.ones_like(window["done"][:, 0])
    pushed = torch.zeros_like(alive)
    patch = window["xi"][:, 0, mdp.terrain_offset:]
    result = {}
    for step in range(window["a"].shape[1]):
        context = window["xi"][:, step]
        if mdp.rough_terrain and mdp.terrain_field is None:
            context = torch.cat((context[..., :mdp.terrain_offset], patch), -1)
        action = window["a"][:, step]
        normalized = mdp.normalize_context(context)
        previous = state
        reward_state = (model.step(previous, action, normalized, force_fp32=True) if observe is not None
                        else model.step(previous, action, normalized))
        state = reward_state
        if event_mode == "factorized" and push_enabled and mdp.ppo_alignment:
            random = torch.rand((len(alive), 2), device=state[0].device, generator=generator)
            state = apply_push(state, context, mdp.dt, mdp.ppo_alignment, random)
        event = window["push_mask"][:, step]
        pushed |= event
        if step+1 in (1, 8, 16, 32) or (observe is not None and step+1 == 16):
            observed = unflatten_state(window["s1_observed"][:, step])
            # The terminal target precedes any post-reset kick. This changes
            # the comparison state only, never the model's input or carry.
            terminal = window["done"][:, step, None]
            scored = (*state[:2], torch.where(terminal, reward_state[2], state[2]), *state[3:])
            error = model.weighted_sq_error(scored, observed).mean(-1)
            if observe is not None:
                observe(step+1, scored, observed, alive, pushed, error)
                alive &= ~window["done"][:, step]
                continue
            forces = model.contact_forces(reward_state, action, normalized) if model.predict_contact_forces else None
            reward = mdp.reward(reward_state, previous, action, window["a_prev"][:, step], context,
                                contact_forces=forces, smooth_contact=True)
            reward_error = (reward - window["r"][:, step]).abs() / mdp.max_step_reward
            buckets = {}
            for label, mask in (("no_push_window", alive & ~pushed), ("push_window", alive & pushed),
                                ("push_endpoint", alive & event), ("non_push_endpoint", alive & ~event)):
                count = int(mask.sum())
                row = {"samples": count}
                for kind, values in (("state", error), ("reward", reward_error)):
                    selected = values[mask]
                    nonfinite = int((~selected.isfinite()).sum())
                    row[f"{kind}_nonfinite_samples"] = nonfinite
                    row[f"{kind}_error"] = float(selected.mean()) if count and not nonfinite else None
                buckets[label] = row
            result[str(step+1)] = buckets
        # A terminal successor remains eligible; its reset is never traversed.
        alive &= ~window["done"][:, step]
    return result


@torch.no_grad()
def evaluate_checkpoints(env, learner, lifecycle, args):
    """Run each frozen Actor in one matched simulator, evaluate every eligible WM."""
    paths = [Path(args.checkpoint), *map(Path, args.wm_eval_checkpoint)]
    if len(set(map(Path.resolve, paths))) != len(paths):
        raise ValueError("Matched evaluation checkpoint paths must be distinct")
    models = {}
    for path in paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        saved = ckpt["args"]
        if ckpt["task"] != learner.cfg.task_id or ckpt["context_dim"] != learner.mdp.context_dim:
            raise ValueError(f"Checkpoint task/context is incompatible: {path}")
        head = ckpt["mdp_config"]
        current_head = learner.mdp.head_config()
        same_configuration = (head.keys() == current_head.keys()
                              and all(head[key] == current_head[key] for key in head
                                      if key not in ("base_com_offset", "terrain_field")))
        if not same_configuration:
            raise ValueError(f"Checkpoint control, reward or context schema differs: {path}")
        overrides = {name: saved[name] for name in
                     ("wm_hidden", "test_hidden_dims", "policy_hidden", "hist", "network_style",
                      "actor_normalization", "learn_action_std", "collection_noise_std",
                      "wm_input_mode", "wm_geometry_mode", "wm_height_spacing", "contact_force_head",
                      "wm_transition_mode", "nominal_errors") if name in saved}
        if saved.get("nominal_errors", learner.cfg.nominal_errors) != learner.cfg.nominal_errors:
            raise ValueError("Matched evaluation requires identical nominal state scales")
        # Use the evaluation terrain field for all models and preserve saved weights.
        builder = copy(learner)
        builder.cfg = replace(learner.cfg, **overrides)
        wm, actor = builder._make_world_model().to(learner.device), builder._make_policy().to(learner.device)
        wm.load_state_dict(ckpt["wm"])
        actor.load_state_dict(ckpt["pi"])
        models[str(path)] = (wm.eval(), actor.eval(), saved.get("wm_event_mode", "factorized"),
                             saved.get("wm_push_enabled", True))
    actors = {path: model[1] for path, model in models.items()}
    for path in args.wm_eval_ppo_policy:
        if path in actors:
            raise ValueError(f"Duplicate frozen policy path: {path}")
        actors[path] = torch.jit.load(path, map_location=learner.device).eval()
    keys = ("s", "s1_observed", "a", "a_prev", "xi", "done", "push_mask", "r")
    result = {}
    extended = getattr(args, "physical_diagnostics", False)
    if extended:
        from .physical_diagnostics import PhysicalDiagnostics
        diagnostics = PhysicalDiagnostics(args, learner.mdp, models)
    raw = env.unwrapped
    event = raw.event_manager
    timers = getattr(event, "_interval_term_time_left_wp", None)
    if timers is None:
        timers = event._interval_term_time_left
    timer_views = [raw._d5w_tensor(timer) for timer in timers]
    initial_timers = [timer.clone() for timer in timer_views]
    from basic_loco_lib.envs.basic.simulation.gym_history import D5wGymHistoryWrapper

    for source, actor in actors.items():
        if isinstance(env, D5wGymHistoryWrapper):
            obs, _ = env.reset(seed=args.seed)
        else:
            env.env.reset(seed=args.seed)
            obs = env.get_observations()
        for timer, initial in zip(timer_views, initial_timers):
            timer.copy_(initial)
        transitions = []
        control = defaultdict(list)
        for step in range(args.steps):
            lifecycle.play_command(args, env, step)
            policy_obs = obs["policy"]
            if extended:
                # Update the latest command slots after an externally scheduled
                # change or reset, without advancing the observation history.
                policy_obs = policy_obs.clone()
                policy_obs[:, 15:18] = (raw.command_manager.get_term("base_velocity").command
                                         * policy_obs.new_tensor((2., 2., .25)))
                terrain = raw.scene.terrain
                terrain_ids = torch.stack(tuple(raw._d5w_tensor(getattr(terrain, k))
                                                for k in ("terrain_levels", "terrain_types")), -1).clone()
            action = actor(policy_obs)
            if action.shape != (env.num_envs, learner.mdp.num_joints):
                raise ValueError(f"Unexpected Actor output shape from {source}: {action.shape}")
            obs, _, _, extras = env.step(action.clamp(-10, 10))
            transition = extras["mimic_wm"]
            if extended:
                row = {key: transition[key].detach().to("cpu", copy=True) for key in keys}
                row["terrain"] = terrain_ids.cpu()
                row["actor_raw"] = action.detach().to("cpu", copy=True)
                executed = raw._d5w_delayed_actions.clone()
                executed[:, :12] += transition["xi"][:, 36:48] * raw._d5w_inverse_leg_scale
                # A reset may clear controller buffers after applying the action.
                diagnostics.observe_controller(row, executed.cpu())
                transitions.append(row)
            else:
                transitions.append({key: transition[key].to(learner.device).clone() for key in keys})
            for key, value in extras["velocity_metrics"].items():
                if key in {"Eval/vx_mae", "Eval/vy_mae", "Eval/wz_mae", "Eval/failure_rate",
                           "Eval/real_objective_norm"}:
                    control[key].append(float(value))
        if extended:
            control_summary = {key: sum(values)/len(values) for key, values in control.items()}
            diagnostics.score_source(source, transitions, control_summary)
            continue
        size = len(transitions)//32 * 32
        window = {}
        for key in keys:
            values = torch.stack([item[key] for item in transitions[:size]])
            window[key] = values.reshape(-1, 32, *values.shape[1:]).transpose(1, 2).flatten(0, 1)
        result[source] = {
            "control": {key: sum(values)/len(values) for key, values in control.items()},
            "real_sim_steps": args.steps*env.num_envs,
            "models": {path: score_windows(wm, learner.mdp, window, event_mode=mode,
                                            push_enabled=push, seed=args.seed)
                       for path, (wm, _, mode, push) in models.items()},
        }
    if extended:
        return diagnostics.finish()
    return {"task": args.task, "seed": args.seed, "protocol": "matched actions, sampled events, no oracle",
            "fixed_commands": args.eval_commands, "terrain_curriculum_frozen": True,
            "simulator_push_enabled": learner.cfg.wm_push_enabled, "sources": result}
