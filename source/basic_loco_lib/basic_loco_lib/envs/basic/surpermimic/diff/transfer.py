"""Explicit v4 flat-to-rough initialization, with fresh training state."""
import torch
from .dynamics import validate_transition_checkpoint
from .terrain import TERRAIN_CONTEXT_DIM


def flat_to_rough_weights(checkpoint, mdp, world_model, policy, task_id, input_mode, geometry_mode):
    saved = checkpoint.get('args', {})
    validate_transition_checkpoint(saved, world_model.transition_mode)
    source = checkpoint.get('task', '')
    if saved.get('contact_force_head',False)!=world_model.predict_contact_forces:
        raise ValueError('Flat source has a different contact-force-head schema; train a new compatible Flat WM first')
    canonical = lambda task: task + '-Newton' if task.endswith('-WM') else task
    if '-Flat-WM' not in source or canonical(source.replace('-Flat-WM','-Rough-WM')) != canonical(task_id):
        raise ValueError('Transfer requires a Flat WM checkpoint and a Rough WM target on the same backend')
    old_head, new_head = checkpoint.get('mdp_config',{}), mdp.head_config()
    old_alignment = old_head.get('ppo_alignment')
    if (old_head.get('objective_version') != 4 or not old_alignment or
            not mdp.rough_terrain or not mdp.ppo_alignment):
        raise ValueError('Transfer requires a PPO-aligned v4 Flat checkpoint and v4 Rough target')
    old_dim = old_alignment['context_dim']
    if checkpoint.get('context_dim') != old_dim or mdp.terrain_offset != old_dim:
        raise ValueError('Domain context layout differs; terrain must follow the full Flat context')
    expected = dict(mdp.ppo_alignment)
    expected.pop('terrain_offset', None)
    expected['context_dim'] = old_dim
    source_layout=dict(old_alignment)
    if input_mode == 'physical':
        # Known task commands are not physical WM inputs; Flat's 8s direct
        # velocities can initialize Rough's 10s heading task before warmup.
        for key in ('resampling_time','heading_gain','heading','vx','vy','wz',
                    'standing_fraction','zero_vy_fraction','zero_wz_fraction'):
            expected.pop(key,None);source_layout.pop(key,None)
    if expected != source_layout:
        raise ValueError('Flat checkpoint has incompatible domain/command layout')
    if saved.get('wm_input_mode','legacy') != input_mode or saved.get('wm_geometry_mode','none') != geometry_mode:
        raise ValueError('Preserve the source WM input/geometry modes for transfer')
    for key, value in new_head.items():
        if key in ('reward_weights','rough_terrain','terrain_patch_version','terrain_query','terrain_field','ppo_alignment','base_com_offset','posture_reward_version','base_clearance_mode','leg_action_rate_linear_tail'):
            continue
        if old_head.get(key) != value:
            raise ValueError(f'Flat checkpoint has incompatible MDP field: {key}')
    # Base COM is randomized per environment and already carried in context;
    # a different startup realization is not a controller/schema change.
    pi = checkpoint['pi']
    target_pi = policy.state_dict()
    if pi.keys() != target_pi.keys() or any(pi[k].shape != target_pi[k].shape for k in pi):
        raise ValueError('Preserve the source Actor architecture and normalization for transfer')
    old, target = checkpoint['wm'], world_model.state_dict()
    if old.keys() != target.keys():
        raise ValueError('WM architectures differ; preserve hidden layers and geometry mode')
    migrated = {}
    model_terrain_dim = world_model.terrain_model_dim
    base = 13 + 3 * mdp.num_joints + old_alignment.get("action_filter_offset", old_dim)
    for key, dest in target.items():
        src = old[key]
        if key in ('net.0.weight','contact_force_net.0.weight'):
            if src.shape[0] != dest.shape[0] or src.shape[1] + model_terrain_dim != dest.shape[1]:
                raise ValueError('WM first-layer shape is incompatible with v4 flat-to-rough transfer')
            value = torch.zeros_like(dest, device='cpu')
            value[:, :base] = src[:, :base]
            value[:, base+model_terrain_dim:] = src[:, base:]
        elif key == 'termination_net.0.weight':
            if src.shape[0] != dest.shape[0] or src.shape[1] + TERRAIN_CONTEXT_DIM != dest.shape[1]:
                raise ValueError('Termination head context shape differs')
            value = torch.zeros_like(dest, device='cpu')
            value[:, :src.shape[1]] = src
        elif key in ('in_norm.mean','in_norm.var'):
            if src.numel() + model_terrain_dim != dest.numel():
                raise ValueError('WM input normalization shape differs')
            value = torch.ones_like(dest, device='cpu') if key.endswith('var') else torch.zeros_like(dest,device='cpu')
            value[:base] = src[:base]
            value[base+model_terrain_dim:] = src[base:]
        elif key.endswith('.count'):
            # Fresh terrain statistics must adapt during WM warmup even when
            # the Flat normalizer had already reached max_count.
            value = torch.zeros_like(dest,device='cpu')
        elif src.shape == dest.shape:
            value = src
        else:
            raise ValueError(f'WM parameter shape differs: {key}')
        migrated[key] = value
    return pi, migrated
