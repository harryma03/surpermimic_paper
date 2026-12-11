"""Fresh simulator sequences, never inserted into replay or normalization."""
import torch
from basic_loco_lib.algo.surpermimic.geometry import unflatten_state


def _policy_action(env, learner):
    obs = env.get_observations()['policy'].to(learner.device)
    if hasattr(learner, 'policy_observation'):
        obs = learner.policy_observation(obs)
    return learner.pi(obs).clamp(-10, 10)


@torch.no_grad()
def validate_predictions(env,learner,steps=64):
    if steps < 32:
        raise ValueError('Independent WM validation requires at least 32 control steps')
    transitions=[]
    for _ in range(steps):
        action=_policy_action(env,learner)
        _,_,_,extras=env.step(action.to(env.device))
        transitions.append({k:extras['mimic_wm'][k].detach().to(learner.device).clone()
                            for k in ('s','s1','a','a_prev','xi','done','model_valid','r','contact_forces')
                            + (('depth',) if hasattr(learner.wm, 'step_visual') else ())})
    groups={'position':slice(0,3),'orientation':slice(3,6),'linear_velocity':slice(6,9),
            'angular_velocity':slice(9,12),'leg_position':slice(12,24),
            'leg_velocity':slice(28,40),
            'wheel_velocity':slice(40,44)}
    sums={};counts={}
    for start in range(0,steps-31,32):
        state=unflatten_state(transitions[start]['s'])
        latent = (learner.pi.encode(transitions[start]['depth'].float()/255).detach()
                  if hasattr(learner.wm, 'step_visual') else None)
        patch=(transitions[start]['xi'][...,learner.mdp.terrain_offset:]
               if learner.mdp.rough_terrain and learner.mdp.terrain_field is None else None)
        valid=torch.ones(env.num_envs,device=learner.device)
        for t in range(32):
            tr=transitions[start+t]
            valid=valid*tr['model_valid'].float()
            previous=state
            context=tr['xi']
            if patch is not None:
                context=torch.cat((context[...,:learner.mdp.terrain_offset],patch),-1)
            if latent is not None:
                state, latent = learner.wm.step_visual(state,tr['a'],learner.mdp.normalize_context(context),latent)
            else:
                state=learner.wm.step(state,tr['a'],learner.mdp.normalize_context(context))
            if t+1 in (1,8,16,32):
                error=learner.wm.state_error(state,unflatten_state(tr['s1'])).square()
                horizon=str(t+1)
                counts[horizon]=counts.get(horizon,0.)+float(valid.sum())
                for name,sl in groups.items():
                    key=f'{horizon}/{name}_mse'
                    sums[key]=sums.get(key,0.)+float((error[...,sl].mean(-1)*valid).sum())
                # Same real actions, commands, initial states and masks. This
                # measures reward bias from prediction error, rather than
                # comparing replay imagination with a different live batch.
                predicted_reward=learner.mdp.reward(state,previous,tr['a'],tr['a_prev'],context,
                    contact_forces=learner._imagined_contact_forces(state,tr['a'],context),smooth_contact=True)
                real_reward=learner.mdp.reward(unflatten_state(tr['s1']),unflatten_state(tr['s']),
                                              tr['a'],tr['a_prev'],tr['xi'],contact_forces=tr['contact_forces'].reshape(-1,4,3))
                for name,value in (('predicted_objective_norm',predicted_reward),('real_objective_norm',real_reward)):
                    key=f'{horizon}/{name}'
                    sums[key]=sums.get(key,0.)+float((value*valid).sum()/learner.mdp.max_step_reward)
                key=f'{horizon}/manager_objective_norm'
                sums[key]=sums.get(key,0.)+float((tr['r']*valid).sum()/learner.mdp.max_step_reward)
            valid=valid*(~tr['done']).float()
    metrics={k:(v/counts[k.split('/')[0]] if counts[k.split('/')[0]] else None) for k,v in sums.items()}
    return dict(source='fresh real trajectories; no replay/normalizer/optimizer updates',
                real_interactions=steps*env.num_envs,valid_samples=counts,metrics=metrics)


def _qualify_action_response_rows(rows):
    """Apply the original cross-epsilon criterion without scanning all rows per row."""
    values_by_group = {}
    for row in rows:
        if row['qualified']:
            key = row['direction'], row['horizon'], row['env']
            values_by_group.setdefault(key, []).append(row['real_fd'])
    consistent_by_group = {}
    for key, values in values_by_group.items():
        consistent_by_group[key] = (
            len(values) >= 2 and all(value * values[0] > 0 for value in values)
            and (max(values)-min(values))/max(max(abs(value) for value in values), .01) < .5)
    eligible = []
    for row in rows:
        key = row['direction'], row['horizon'], row['env']
        row['eligible'] = bool(row['qualified'] and consistent_by_group.get(key, False))
        if row['eligible']:
            eligible.append(row)
    return eligible


@torch.no_grad()
def validate_action_response(env,learner):
    """Paired real prefix replay; strict rejection of differing initial/contact states.

    This is validation only: no optimizer, Replay or normalization update.
    Solver internal state cannot be restored exactly; baseline repeats estimate
    noise, and branch contact switches are rejected. Saturation is observed at
    control endpoints, not every internal physics substep.
    """
    from basic_loco_lib.algo.surpermimic.geometry import matvec
    from basic_loco_lib.algo.surpermimic import networks
    raw=env.unwrapped;n=env.num_envs;actions=[];prefix=16;H=8;interaction_count=0
    def branch(direction=None,eps=0.):
        nonlocal interaction_count
        env.env.reset(seed=7183);torch.manual_seed(7183)
        for t in range(prefix):
            if len(actions)<=t:actions.append(_policy_action(env,learner).clone())
            env.step(actions[t]);interaction_count+=n
        initial=raw.snapshot().clone();context=raw.context().clone();force=raw._d5w_tensor(raw.scene['contact_forces'].data.net_forces_w).clone()
        latent = (learner.pi.encode(raw.visual_observation()).detach()
                  if hasattr(learner.wm, 'step_visual') else None)
        states=[];contexts=[];contacts=[];done=[];saturated=[];actual=[]
        for t in range(H):
            if len(actions)<=prefix+t:actions.append(_policy_action(env,learner).clone())
            a=actions[prefix+t].clone()
            if direction is not None:a+=eps*direction
            contexts.append(raw.context().clone());actual.append(a.clone())
            _,_,d,extra=env.step(a);interaction_count+=n
            states.append(extra['mimic_wm']['s1'].clone());done.append(d.clone())
            contacts.append(raw._d5w_tensor(raw.scene['contact_forces'].data.net_forces_w).norm(dim=-1)>1)
            robot=raw.scene['robot'].data
            saturated.append((raw._d5w_tensor(robot.computed_torque)-raw._d5w_tensor(robot.applied_torque)).abs().amax(-1)>1e-3)
        values=unflatten_state(torch.stack(states));wz=matvec(values[1].transpose(-1,-2),values[3])[...,2]
        return dict(initial=initial,context=context,force=force,wz=wz,done=torch.stack(done),contacts=torch.stack(contacts),saturated=torch.stack(saturated),actions=torch.stack(actual),contexts=torch.stack(contexts),latent=latent)
    bases=[branch() for _ in range(3)];noise=torch.stack([b['wz'] for b in bases]).amax(0)-torch.stack([b['wz'] for b in bases]).amin(0)
    report={'source':'new real Newton paired prefix replay, no WM fitting','solver_internal_state_restored':False,'rows':[]}
    directions={'FL_wheel':torch.eye(16,device=learner.device)[12], 'FL_hip':torch.eye(16,device=learner.device)[0]}
    diff=torch.zeros(16,device=learner.device);diff[12:]=diff.new_tensor([-1.,1.,-1.,1.]);directions['left_right_diff']=diff
    dtype=networks.AMP_DTYPE;flags=[p.requires_grad for p in learner.wm.parameters()];learner.wm.requires_grad_(False);networks.AMP_DTYPE=None
    try:
        with torch.enable_grad():
            a=bases[0]['actions'].detach().requires_grad_();state=unflatten_state(bases[0]['initial']);context=bases[0]['context'];pred=[]
            latent=bases[0]['latent']
            for t in range(H):
                if latent is not None:
                    state,latent=learner.wm.step_visual(state,a[t],learner.mdp.normalize_context(context),latent)
                else:
                    state=learner.wm.step(state,a[t],learner.mdp.normalize_context(context))
                context=learner.mdp.next_context(context,a[t],state);pred.append(matvec(state[1].transpose(-1,-2),state[3])[...,2])
            grads={h:torch.autograd.grad(pred[h-1].sum(),a,retain_graph=True)[0][:h].sum(0) for h in (1,4,8)}
        for name,direction in directions.items():
            for eps in (.01,.03,.05):
                plus,minus=branch(direction,eps),branch(direction,-eps)
                initial=(plus['initial']-minus['initial']).abs().amax(-1)<1e-5
                initial &= (plus['context']-minus['context']).abs().amax(-1)<1e-5
                initial &= (plus['force']-minus['force']).norm(dim=-1).amax(-1)<.05
                initial &= (plus['initial']-bases[0]['initial']).abs().amax(-1)<1e-5
                for h in (1,4,8):
                    fd=(plus['wz'][h-1]-minus['wz'][h-1])/(2*eps);model=(grads[h]*direction).sum(-1)
                    contact=plus['force'].norm(dim=-1)>1
                    stable=~((plus['contacts'][:h]!=contact).any((0,2))|(minus['contacts'][:h]!=contact).any((0,2)))
                    valid=initial&stable&~(plus['done'][:h]|minus['done'][:h]|plus['saturated'][:h]|minus['saturated'][:h]).any(0)
                    valid &= (fd.abs()*2*eps>torch.maximum(noise[h-1]*5,noise.new_full((n,),1e-4)))
                    for i in range(n):report['rows'].append(dict(direction=name,epsilon=eps,horizon=h,env=i,real_fd=float(fd[i]),model_gradient=float(model[i]),qualified=bool(valid[i]),baseline_noise=float(noise[h-1,i])))
        print(f"Action-response validation: qualifying {len(report['rows'])} records", flush=True)
        eligible = _qualify_action_response_rows(report['rows'])
        report.update(real_interactions=interaction_count,eligible_rows=len(eligible),sign_accuracy=sum(r['real_fd']*r['model_gradient']>0 for r in eligible)/max(1,len(eligible)),gradient_mae=sum(abs(r['real_fd']-r['model_gradient']) for r in eligible)/max(1,len(eligible)))
        return report
    finally:
        networks.AMP_DTYPE=dtype
        for p,flag in zip(learner.wm.parameters(),flags):p.requires_grad_(flag)
