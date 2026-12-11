"""Capture complete numerical WM and BPTT/critic updates, not collection.

Replay sampling, validation, schedules, logs and rollback stay on the host.
Each graph has its own memory pool; no replay ordering assumptions are shared
between world-model training and actor/critic warmup or active training.
"""
import torch

from basic_loco_lib.algo.surpermimic.cuda_graph import CapturedUpdate, optimizer_step, prepare_optimizer
from basic_loco_lib.algo.surpermimic.geometry import unflatten_state
from basic_loco_lib.algo.surpermimic.learner import _set_requires_grad


class VelocityCudaUpdates:
    def __init__(self, learner):
        self.l = learner
        self.wm_graphs = {}
        self.policy_graph = None
        self.policy_mode = None
        self.policy_graphs = {}

    def invalidate(self, policy_only=False):
        """Optimizer state and gradient buffers can be replaced on load/rollback."""
        self.policy_graph = None
        self.policy_mode = None
        self.policy_graphs.clear()
        for model in (self.l.pi,self.l.critic):
            for p in model.parameters(): p.grad = None
        if not policy_only:
            self.wm_graphs.clear()
            for p in self.l.wm.parameters(): p.grad = None

    def _wm_core(self, data):
        l = self.l
        failure = torch.zeros((), device=l.device)
        losses, errors, norms, bces, force_losses, force_maes = [], [], [], [], [], []
        for i in range(data['s'].shape[0]):
            window = {k:v[i] for k,v in data.items()}
            predicted = l._wm_rollout_fn(window['s'],window['a'],window['xi'])
            loss,error = l._wm_err_fn(predicted,window['s1'],window['mask'])
            bce = loss.new_zeros(())
            if l.mdp.ppo_alignment and l.cfg.learned_termination:
                logits=l.wm.termination_logits(predicted,l.mdp.normalize_context(window['xi']))
                raw=torch.nn.functional.binary_cross_entropy_with_logits(logits,window['failure'].float(),reduction='none')
                bce=(raw*window['mask']).sum()/window['mask'].sum().clamp(min=1)
                loss=loss+bce
            force_loss,force_mae=l._contact_force_loss(window)
            loss=loss+l.cfg.contact_force_loss_weight*force_loss
            force_losses.append(force_loss.detach());force_maes.append(force_mae.detach())
            norms.append(optimizer_step(loss,l.opt_wm,l.wm.parameters(),failure))
            last_mask=window['mask'][:,-1]
            errors.append(((error*last_mask).sum()/last_mask.sum().clamp(min=1)).detach())
            losses.append(loss.detach());bces.append(bce.detach())
        result=dict(loss=torch.stack(losses),error=torch.stack(errors),norm=torch.stack(norms),
                    bce=torch.stack(bces),force_loss=torch.stack(force_losses),force_mae=torch.stack(force_maes),failure=failure)
        result.update({f'pred_{i}':value.detach() for i,value in enumerate(predicted)})
        return result

    def world_model_updates(self):
        l=self.l
        prepare_optimizer(l.opt_wm,l.device)
        for module in (l.wm,l.pi,l.critic):
            _set_requires_grad(module,True)
        remaining=l.cfg.wm_batches
        while remaining:
            seen=getattr(l,'_wm_updates_seen',0)
            # Preserve exact validation boundaries, including arbitrary batch counts.
            n=1 if not hasattr(l,'_wm_validation_error') else min(
                remaining,l.cfg.validation_every_updates-seen%l.cfg.validation_every_updates)
            windows=[l._wm_batch() for _ in range(n)]
            fields=('s','s1','a','xi','mask','failure') + (('contact_forces',) if l.cfg.contact_force_head else ())
            data={k:torch.stack([w[k] for w in windows]) for k in fields}
            if seen < l.cfg.wm_batches and n != l.cfg.wm_batches:
                # The initial validation after the first WM minibatch is a
                # one-off boundary, not a permanent graph/input allocation.
                out=self._wm_core(data)
                if out['failure'].item():
                    raise FloatingPointError('WM: non-finite loss/gradient; Adam updates skipped')
            else:
                if n not in self.wm_graphs:
                    self.wm_graphs[n]=CapturedUpdate(self._wm_core,[l.wm],[l.opt_wm],l.device,f'WM x{n}')
                out=self.wm_graphs[n](data)
            for name,value in (('WM/contact_force_loss',out['force_loss']),('WM/contact_force_mae_N',out['force_mae']),('WM/termination_bce',out['bce']),('WM/grad_norm_before_clip',out['norm']),
                               ('WM/gradient_clipped',(out['norm']>1).float())):
                l._episode_metrics.setdefault(name,[]).append(value.detach().clone().reshape(-1))
            l._wm_updates_seen=seen+n
            if l._diagnostics_due() and (l.cfg.diagnostics_interval==1 or (seen+n)%l.cfg.wm_batches==0):
                l._record_wm_diagnostics(tuple(out[f'pred_{i}'] for i in range(6)),windows[-1])
            if l._wm_updates_seen%l.cfg.validation_every_updates==0 or not hasattr(l,'_wm_validation_error'):
                l._validate_world_model()
            remaining-=n
        count=torch.tensor([sum(g.replays for g in self.wm_graphs.values())],device=l.device,dtype=torch.float32)
        l._episode_metrics.setdefault('Perf/cuda_wm_replays',[]).append(count)
        return out['loss'][-1],out['error'][-1]

    def _policy_core(self, data, active, actor_only=False):
        l=self.l;cfg=l.cfg
        failure=torch.zeros((),device=l.device)
        state=unflatten_state(data['s']);context=data['xi'];frames=data['f'];previous_action=data['a_prev']
        history={k.removeprefix('hist_'):v for k,v in data.items() if k.startswith('hist_')}
        with torch.no_grad():
            obs_hist=l._actor_replay_history(history)
            critic_hist=l._critic_replay_history(history)
        _set_requires_grad(l.wm,False);_set_requires_grad(l.critic,False)
        H,B=cfg.horizon,cfg.pi_batch
        states=[];prev_states=[];carry=[];actions=[];previous=[];contexts=[];next_contexts=[];all_frames=[]
        try:
            with torch.set_grad_enabled(active):
                for _ in range(H):
                    previous.append(previous_action);contexts.append(context);prev_states.append(state)
                    state,action,obs_hist,frames,context,physical=l._imag_step_fn(
                        state,obs_hist,frames,context,l._imagination_randomness(state))
                    states.append(physical);carry.append(state);actions.append(action)
                    next_contexts.append(context);all_frames.append(frames);previous_action=action
                def flat(xs): return torch.stack(xs).flatten(0,1)
                physical=tuple(flat([s[i] for s in states]) for i in range(6))
                previous_states=tuple(flat([s[i] for s in prev_states]) for i in range(6))
                rewards,dones=l._reward_term_fn(physical,previous_states,flat(all_frames),flat(actions),flat(previous),flat(contexts))
                zero_fraction=(rewards.detach()==0).float().mean()
                negative_fraction=(rewards.detach()<0).float().mean()
                rewards=rewards.view(H,B);dones=dones.view(H,B)
                # PyTorch cumprod's backward tests for zeros via a host scalar.
                # The paper's sequential survival product has the same values
                # and gradients, including zero survival, and is capture-safe.
                survival_steps=[];running=torch.ones(B,device=l.device)
                for probability in dones.unbind(0):
                    running=running*(1-probability);survival_steps.append(running)
                alive=torch.stack(survival_steps)
                continuation=torch.cat((torch.ones(1,B,device=l.device),alive[:-1]),0)
                discount=cfg.gamma**torch.arange(H,device=l.device,dtype=torch.float32)[:,None]
                objective=(discount*continuation*rewards).sum(0)
                survival=alive[-1]
                reward_sum=(continuation*rewards).detach().sum(0)
                feats=l._critic_feat_fn(tuple(flat([s[i] for s in carry]) for i in range(6)),
                    flat(all_frames),flat(next_contexts),flat(actions)).view(H,B,-1)
                critic_input=l._pack_critic_rollout(critic_hist,feats)
                vmax=l.mdp.max_step_reward/(1-cfg.gamma)
                if not cfg.no_critic:
                    objective=objective+cfg.gamma**H*survival*l.critic(critic_input[-1]).clamp(max=vmax)
                loss=-objective.mean()
                probe=l.mdp.pack_history(obs_hist.detach(),l.mdp.actor_dims)
                with torch.no_grad():
                    before=l.pi(probe).clamp(-10,10)
                    real_before=l.pi(data['real_policy']).clamp(-10,10)
                grad_norm=optimizer_step(loss,l.opt_pi,l.pi.parameters(),failure,.1) if active else loss.new_zeros(())
        finally:
            _set_requires_grad(l.wm,True);_set_requires_grad(l.critic,True)
        value_loss=loss.new_zeros(())
        if not cfg.no_critic and not actor_only:
            with torch.no_grad():
                values=l.critic(critic_input.detach().flatten(0,1)).view(H+1,B).clamp(max=vmax)
                target=values[-1];targets=[]
                for t in range(H-1,-1,-1):
                    target=rewards[t].detach()+cfg.gamma*(1-dones[t].detach())*((1-cfg.lam)*values[t+1]+cfg.lam*target)
                    targets.append(target)
                targets=torch.stack(targets[::-1]).clamp(max=vmax).flatten()
            inputs=critic_input[:-1].detach().reshape(-1,critic_input.shape[-1])
            if cfg.critic_normalization:l.critic.norm.update(inputs)
            for _ in range(cfg.critic_epochs):
                permutation=torch.randperm(len(inputs),device=l.device)
                for indices in permutation.tensor_split(cfg.critic_minibatches):
                    value_loss=((l.critic(inputs[indices])-targets[indices])**2).mean()
                    optimizer_step(value_loss,l.opt_v,l.critic.parameters(),failure)
        return dict(loss=loss.detach(),value_loss=value_loss.detach(),reward=(reward_sum/H/l.mdp.max_step_reward).mean(),
            grad_norm=grad_norm.detach(),survival=survival.detach().mean(),zero_fraction=zero_fraction,
            negative_fraction=negative_fraction,probe=probe,before=before,real_before=real_before,failure=failure)

    def policy_update(self):
        l=self.l;cfg=l.cfg
        start_at=max(cfg.wm_only_iters+cfg.critic_warmup_iters,l._guard_frozen_until,l._guard_ramp_start)
        active=l._actor_is_ready(start_at)
        ramp=min(1.,max(0.,l.iteration-start_at+1)/max(1,cfg.actor_ramp_iters))
        lr=l.lr_at(l.iteration)*cfg.actor_lr_scale*l._guard_scale*ramp if active else 0.
        for optimizer in (l.opt_wm,l.opt_pi,l.opt_v):prepare_optimizer(optimizer,l.device)
        for g in l.opt_pi.param_groups:g['lr'].fill_(lr)
        actor_only = getattr(l, '_actor_only_update', False)
        mode = (active, actor_only)
        if self.policy_mode is not None and self.policy_mode[0] != active:
            # A formerly frozen Actor can acquire new gradient buffers. Never
            # reuse a warmup graph captured before that transition.
            self.policy_graphs.clear()
        if mode not in self.policy_graphs:
            label = 'Actor refinement' if actor_only else ('BPTT+critic' if active else 'critic warmup')
            self.policy_graphs[mode]=CapturedUpdate(lambda d:self._policy_core(d,active,actor_only),
                [l.wm,l.pi,l.critic],[l.opt_pi,l.opt_v],l.device,label)
        self.policy_graph=self.policy_graphs[mode]
        self.policy_mode=mode
        start,history=l._sample_valid_starts(cfg.pi_batch)
        data=dict(start);data.update({f'hist_{k}':v for k,v in history.items()})
        data['real_policy']=l.env.get_observations()['policy'].to(l.device).detach()
        diagnostics=l._diagnostics_due() and active
        before=torch.nn.utils.parameters_to_vector(l.pi.parameters()).detach().clone() if diagnostics else None
        wm_versions=[p._version for p in l.wm.parameters()]
        out=self.policy_graph(data)
        assert wm_versions==[p._version for p in l.wm.parameters()], 'WM changed during BPTT'
        metrics={'Actor/learning_rate':lr,'Actor/update_enabled':float(active),'Actor/lr_ramp_fraction':ramp if active else 0.,
            'Actor/wm_parameters_unchanged':1.,'Imagined/zero_reward_fraction':out['zero_fraction'],
            'Imagined/negative_reward_fraction':out['negative_fraction'],
            'Perf/cuda_policy_replays':float(sum(g.replays for g in self.policy_graphs.values())),
            'Perf/cuda_peak_memory_gib':torch.cuda.max_memory_allocated(l.device)/2**30}
        if diagnostics:
            with torch.no_grad():
                after=torch.nn.utils.parameters_to_vector(l.pi.parameters()).detach();delta=after-before
                grads=torch.cat([p.grad.flatten() for p in l.pi.parameters() if p.grad is not None])
                metrics.update({'Actor/grad_norm_before_clip':out['grad_norm'],'Actor/grad_norm_after_clip':grads.norm(),
                    'Actor/grad_abs_max_after_clip':grads.abs().max(),'Actor/parameter_delta_norm':delta.norm(),
                    'Actor/parameter_delta_relative':delta.norm()/before.norm().clamp(min=1e-12),
                    'Actor/parameter_delta_abs_max':delta.abs().max(),
                    'Actor/action_delta_rms':(l.pi(out['probe']).clamp(-10,10)-out['before']).square().mean().sqrt(),
                    'Actor/action_delta_real_obs_rms':(l.pi(data['real_policy']).clamp(-10,10)-out['real_before']).square().mean().sqrt()})
        for name,value in metrics.items():
            value=torch.as_tensor(value,device=l.device).detach().clone().reshape(-1)
            l._episode_metrics.setdefault(name,[]).append(value)
        l._last_actor_update_enabled=active
        return out['loss'],out['value_loss'],out['reward'],out['grad_norm'],out['survival']
