"""Probe Actor objective components without changing optimizers or RNG streams."""
import torch

from basic_loco_lib.algo.surpermimic.geometry import unflatten_state


def actor_gradient_diagnostics(learner):
    l = learner
    devices = [l.device.index if l.device.index is not None else torch.cuda.current_device()] if l.device.type == 'cuda' else []
    modules = (l.wm, l.critic)
    flags = [[p.requires_grad for p in m.parameters()] for m in modules]
    try:
        for module in modules:
            module.requires_grad_(False)
        with torch.random.fork_rng(devices=devices), torch.enable_grad():
            start, history = l._sample_valid_starts(l.cfg.gradient_diagnostics_batch)
            state = unflatten_state(start['s'])
            context, frames, previous = start['xi'], start['f'], start['a_prev']
            with torch.no_grad():
                hist = l._actor_replay_history(history)
                critic_hist = l._critic_replay_history(history)
            groups = {name: state[0].new_zeros(len(frames))
                      for name in ('tracking', 'action_rate', 'regularization')}
            alive = torch.ones_like(groups['tracking'])
            feats = []
            for t in range(l.cfg.horizon):
                old, ctx = state, context
                state, action, hist, frames, context, physical = l._imag_step(
                    state, hist, frames, context, l._imagination_randomness(state))
                terms = l.mdp.reward_terms(physical, old, action, previous, ctx,
                    contact_forces=l._imagined_contact_forces(physical,action,ctx),smooth_contact=True)
                weighted = {k: l.mdp.reward_weights.get(k, 0.) * v for k, v in terms.items()}
                raw = sum(weighted.values())
                # The positive-reward clamp's local derivative is shared by all
                # terms; ignoring it would diagnose a different objective.
                gate = ((raw >= 0).detach() if l.mdp.only_positive_rewards
                        else torch.ones_like(raw)) * l.mdp.dt
                parts = {name: torch.zeros_like(raw) for name in groups}
                for key, value in weighted.items():
                    name = ('tracking' if key in ('tracking_lin_vel', 'tracking_ang_vel')
                            else 'action_rate' if key in ('leg_action_rate', 'wheel_action_rate')
                            else 'regularization')
                    parts[name] = parts[name] + value
                for name in groups:
                    groups[name] = groups[name] + l.cfg.gamma**t * alive * gate * parts[name]
                _, done = l._reward_term(physical, old, frames, action, previous, ctx)
                alive = alive * (1-done)
                feats.append(l._critic_features(state, frames, context, action))
                previous = action
            if not l.cfg.no_critic:
                critic_input = l._pack_critic_rollout(critic_hist, torch.stack(feats))[-1]
                value = l.critic(critic_input).clamp(max=l.mdp.max_step_reward/(1-l.cfg.gamma))
                groups['bootstrap'] = l.cfg.gamma**l.cfg.horizon * alive * value
            params = tuple(l.pi.parameters())
            vectors, metrics = {}, {}
            for name, value in groups.items():
                gradients = torch.autograd.grad(value.mean(), params, retain_graph=True, allow_unused=True)
                vector = torch.cat([(torch.zeros_like(p) if g is None else g).reshape(-1)
                                    for p, g in zip(params, gradients)])
                vectors[name] = vector
                metrics[name + '_gradient_norm'] = vector.norm().detach()
                metrics[name + '_objective'] = value.mean().detach()
            total = sum(vectors.values())
            metrics['total_gradient_norm'] = total.norm().detach()
            metrics['cancellation_ratio'] = (total.norm()/sum(v.norm() for v in vectors.values()).clamp_min(1e-12)).detach()
            names = list(vectors)
            for i, name in enumerate(names):
                for other in names[i+1:]:
                    a, b = vectors[name], vectors[other]
                    metrics[name + '_vs_' + other + '_cosine'] = (
                        (a*b).sum()/(a.norm()*b.norm()).clamp_min(1e-12)).detach()
            return metrics
    finally:
        for module, saved in zip(modules, flags):
            for parameter, flag in zip(module.parameters(), saved):
                parameter.requires_grad_(flag)
