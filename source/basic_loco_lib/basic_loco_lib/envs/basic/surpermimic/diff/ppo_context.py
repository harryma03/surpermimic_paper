"""Additional replay context for the PPO-aligned flat task (pure Torch).

Suffix after the original 88 values:
heading target, heading enabled, episode step, push time left, then fixed domain values:
friction, restitution, all body masses, all body COM xyz, all inertias.
The sampled domain is observable to the WM only, never to the Actor.
"""
import math
import torch

PREFIX = 88
DOMAIN = 92


def advance_commands(c, state, dt, config, randomness=None):
    """Match Gym heading control and per-episode command resampling order."""
    result = c.clone()
    step = c[..., 90] + 1
    yaw = torch.atan2(state[1][..., 1, 0], state[1][..., 0, 0])
    interval = round(config['resampling_time'] / dt)
    resample = (step > 0) & (step.remainder(interval) == 0)
    # Draw exogenous commands outside the dynamics model; no gradient through RNG.
    random = torch.rand((*yaw.shape,6),device=yaw.device,dtype=yaw.dtype) if randomness is None else randomness
    vx = config['vx'][0] + random[...,0] * (config['vx'][1]-config['vx'][0])
    vy = config['vy'][0] + random[...,1] * (config['vy'][1]-config['vy'][0])
    target = config['heading'][0] + random[...,2] * (config['heading'][1]-config['heading'][0])
    moving = random[...,3] >= config['standing_fraction']
    lateral = random[...,4] >= config['zero_vy_fraction']
    turning = random[...,5] >= config['zero_wz_fraction']
    vx = vx * (vx.abs() > .1) * moving
    vy = vy * (vy.abs() > .1) * moving * lateral
    direct_wz = config['wz'][0] + random[...,2] * (config['wz'][1]-config['wz'][0])
    direct_wz = direct_wz * (direct_wz.abs() > .1) * moving * turning
    target = torch.where(moving & turning, target, yaw)
    result[..., 0] = torch.where(resample, vx, c[..., 0])
    result[..., 1] = torch.where(resample, vy, c[..., 1])
    result[..., 88] = torch.where(resample, target, c[..., 88])
    error = (result[..., 88] - yaw + math.pi).remainder(2*math.pi)-math.pi
    wz = (config['heading_gain'] * error).clamp(*config['wz'])
    direct_wz = torch.where(resample, direct_wz, c[...,2])
    wz = torch.where(c[..., 89] > .5, wz, direct_wz)
    result[..., 2] = wz * (wz.abs() > .1)
    result[..., 90] = step
    remaining = c[..., 91] - dt
    result[..., 91] = torch.where(remaining <= 0, config['push_interval'], remaining)
    return result


def base_com(c, num_bodies, base_index):
    start = DOMAIN + 2 + num_bodies + 3 * base_index
    return c[..., start:start+3]


def apply_push(state, c, dt, config, randomness=None):
    """Known event schedule, newly sampled external velocity; physical reward precedes it."""
    pushed = c[..., 91] <= dt
    v = state[2]
    random = torch.rand((*v.shape[:-1],2),device=v.device,dtype=v.dtype) if randomness is None else randomness
    xy = torch.stack((config['push_x'][0]+random[...,0]*(config['push_x'][1]-config['push_x'][0]),
                      config['push_y'][0]+random[...,1]*(config['push_y'][1]-config['push_y'][0])), -1)
    velocity = torch.cat((torch.where(pushed[...,None], xy, v[...,:2]), v[...,2:3]), -1)
    return (*state[:2], velocity, *state[3:])
