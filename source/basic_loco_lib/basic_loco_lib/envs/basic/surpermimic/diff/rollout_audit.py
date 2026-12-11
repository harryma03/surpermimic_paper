"""Matched-action validation using the imagination terrain-query semantics."""
import torch
from basic_loco_lib.algo.surpermimic.geometry import unflatten_state


@torch.no_grad()
def audit_rollout(wm, mdp, window, *, compare_rewards=True):
    state = unflatten_state(window['s'][:, 0])
    patch = window['xi'][:, 0, mdp.terrain_offset:]
    alive = torch.ones_like(window['done'][:, 0], dtype=torch.float32)
    results = {}
    length = window['a'].shape[1]
    final_error = alive.new_tensor(float('inf'))
    for t in range(length):
        previous = state
        context = window['xi'][:, t]
        if mdp.rough_terrain and mdp.terrain_field is None:
            context = torch.cat((context[:, :mdp.terrain_offset], patch), -1)
        if 'model_valid' in window:
            alive = alive * window['model_valid'][:,t].float()
        state = wm.step(state, window['a'][:,t], mdp.normalize_context(context))
        if t+1 in (1, 8, 16, 32, length):
            truth = unflatten_state(window['s1'][:, t])
            error = wm.weighted_sq_error(state, truth).mean(-1)
            count = alive.sum()
            nominal = (error*alive).sum()/count.clamp(min=1)
            if t+1 == length:
                final_error = torch.where(count > 0, nominal, nominal.new_tensor(float('inf')))
            prefix = f'WM/audit_h{t+1}'
            results[prefix+'_valid_samples'] = count
            results[prefix+'_nominal_loss'] = torch.where(count > 0, nominal, nominal.new_tensor(float('nan')))
        if compare_rewards and t+1 in (1, 8, 16, 32, length):
            # Compare rewards at the SAME actions and context, against both
            # analytic real-state rewards and the simulator manager reward.
            action, prior = window['a'][:,t], window['a_prev'][:,t]
            predicted_force=(wm.contact_forces(state,action,mdp.normalize_context(context)) if wm.predict_contact_forces else None)
            measured_force=(window['contact_forces'][:,t].reshape(-1,4,3) if 'contact_forces' in window else None)
            predicted = mdp.reward(state, previous, action, prior, context,contact_forces=predicted_force,smooth_contact=True)
            real = mdp.reward(truth, unflatten_state(window['s'][:,t]), action, prior, window['xi'][:,t],contact_forces=measured_force)
            scale = mdp.max_step_reward
            for name, value in (
                ('predicted_reward_norm', predicted/scale),
                ('real_state_reward_norm', real/scale),
                ('model_reward_bias_norm', (predicted-real)/scale),
                ('model_reward_mae_norm', (predicted-real).abs()/scale),
                ('manager_reward_norm', window['r'][:,t]/scale),
                ('head_reward_mae_norm', (real-window['r'][:,t]).abs()/scale),
            ):
                mean = (value*alive).sum()/count.clamp(min=1)
                results[prefix+'_'+name] = torch.where(count > 0, mean, mean.new_tensor(float('nan')))
        alive = alive * (~window['done'][:,t]).float()
    return final_error, results


@torch.no_grad()
def audit_event_steps(wm, mdp, window):
    """Teacher-forced, one-step diagnostics, including excluded pushes."""
    initial = unflatten_state(window["s"])
    truth = unflatten_state(window["s1"])
    action, context = window["a"], window["xi"]
    normalized = mdp.normalize_context(context)
    predicted = wm.step(initial, action, normalized)
    state_error = wm.weighted_sq_error(predicted, truth).mean(-1)
    forces = wm.contact_forces(predicted, action, normalized) if wm.predict_contact_forces else None
    reward = mdp.reward(predicted, initial, action, window["a_prev"], context,
                        contact_forces=forces, smooth_contact=True)
    reward_error = (reward - window["r"]).abs() / mdp.max_step_reward
    output = {}
    for label, mask in (("push", window["push_mask"]), ("non_push", ~window["push_mask"])):
        count = mask.sum()
        output[f"WM/{label}_step_samples"] = count.float()
        for kind, error in (("prediction", state_error), ("reward", reward_error)):
            mean = torch.where(mask, error, 0).sum() / count.clamp(min=1)
            output[f"WM/{label}_step_{kind}_error"] = torch.where(count > 0, mean, float("nan"))
    return output
