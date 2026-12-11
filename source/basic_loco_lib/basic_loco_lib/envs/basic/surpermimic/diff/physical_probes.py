"""Counterfactuals and local Jacobians of frozen Titatit world models."""
import torch

from basic_loco_lib.algo.surpermimic.geometry import invariant_features, unflatten_state
from .action_context import queued_action


GROUPS = {
    "root_position": slice(0, 3), "root_orientation": slice(3, 6),
    "root_linear_velocity": slice(6, 9), "root_angular_velocity": slice(9, 12),
    "leg_joint_position": slice(12, 24), "wheel_joint_position": slice(24, 28),
    "leg_joint_velocity": slice(28, 40), "wheel_velocity": slice(40, 44),
}


def vector_in_tangent(state, nominal_rotation):
    p, rotation, v, w, q, qd = state
    relative = nominal_rotation.detach().transpose(-1, -2) @ rotation
    tangent = .5 * torch.stack((relative[..., 2, 1] - relative[..., 1, 2],
                                relative[..., 0, 2] - relative[..., 2, 0],
                                relative[..., 1, 0] - relative[..., 0, 1]), -1)
    return torch.cat((p, tangent, v, w, q, qd), -1)


@torch.no_grad()
def action_equivalence(model, mdp, state, action, context, donor_action, donor_context, delay):
    reference = model.step(state, action, mdp.normalize_context(context), force_fp32=True)
    applied = mdp.applied_action(context, action)
    interventions = {
        "inactive_history": (slice(19, 35) if delay == 1 else slice(3, 19)),
        "command": slice(0, 3), "heading_target": slice(88, 89),
        "gait_context": slice(80, 88), "episode_clock": slice(90, 91),
    }
    if delay > 0:
        start = mdp.action_filter_offset
        interventions["inactive_raw_history"] = slice(start, start + action.shape[-1])
    for support in ("empirical_marginal", "ood_stress"):
        cases = {}
        for name, indices in interventions.items():
            candidate = context.clone()
            candidate[:, indices] = donor_context[:, indices] if support == "empirical_marginal" else context[:, indices] + 20
            cases[name] = (action, candidate)
        if delay > 0:
            cases["pending_current"] = (donor_action if support == "empirical_marginal"
                                        else torch.where(action >= 0, -30., 30.), context)
        for name, (candidate_action, candidate_context) in cases.items():
            applied_error = (mdp.applied_action(candidate_context, candidate_action) - applied).abs().amax(-1)
            prediction = model.step(state, candidate_action, mdp.normalize_context(candidate_context), force_fp32=True)
            delta = model.weighted_sq_error(prediction, reference).mean(-1).sqrt()
            changed = ((candidate_context != context).any(-1) |
                       (candidate_action != action).any(-1))
            yield support, name, changed, applied_error, delta


def jacobian(output, variables):
    """Independent batch rows; sum each output coordinate over environments."""
    rows = [torch.autograd.grad(column.sum(), variables, retain_graph=True)
            for column in output.unbind(-1)]
    return [torch.stack(parts, -2) for parts in zip(*rows)]


@torch.enable_grad()
def dynamics_jacobians(model, mdp, window):
    """Reuse the fitted step and imagination context update, holding future raw actions fixed."""
    initial = unflatten_state(window["s"][:, 0])
    context = window["xi"][:, 0]
    current = window["a"][:, 0].detach().requires_grad_()
    offset = mdp.action_filter_offset
    prior = context[:, offset:offset + current.shape[-1]].detach().requires_grad_()
    history = context[:, 3:35].detach().requires_grad_()
    context = torch.cat((context[:, :3], history, context[:, 35:offset],
                         prior, context[:, offset + current.shape[-1]:]), -1)
    # Equal-valued independent controller and learned-input leaves allow exact
    # chain isolation without approximating the clip/filter/gather derivatives.
    queued = queued_action(context, current, offset, mdp.action_filter_previous_weight)
    applied = mdp.applied_action(context, current)
    controller = jacobian(torch.cat((current.clamp(-10, 10), queued, applied), -1),
                          (current, prior, history))
    encoded = (applied if model.input_mode == "physical" else queued).detach().requires_grad_()
    start = invariant_features(initial).shape[-1]

    def substitute(_module, inputs):
        value, = inputs
        return (torch.cat((value[:, :start], encoded, value[:, start + encoded.shape[-1]:]), -1),)

    with torch.no_grad():
        model.requires_grad_(False)
    hook = model.in_norm.register_forward_pre_hook(substitute)
    try:
        isolated = model.step(initial, current, mdp.normalize_context(context), force_fp32=True)
        learned, = jacobian(vector_in_tangent(isolated, isolated[1]), (encoded,))
    finally:
        hook.remove()
    state = initial
    horizon = {}
    randomness = current.new_full((len(current), 8), .5)
    for step in range(window["a"].shape[1]):
        action = current if step == 0 else window["a"][:, step]
        state = model.step(state, action, mdp.normalize_context(context), force_fp32=True)
        if step + 1 in (1, 2, 3, 4, 8):
            variables = (current, prior, history) if step == 0 else (current,)
            horizon[step + 1] = [j.detach() for j in jacobian(vector_in_tangent(state, state[1]), variables)]
        if step + 1 < window["a"].shape[1]:
            context = mdp.next_context(context, action, state, randomness)
    return horizon, learned.detach(), [j.detach() for j in controller]
