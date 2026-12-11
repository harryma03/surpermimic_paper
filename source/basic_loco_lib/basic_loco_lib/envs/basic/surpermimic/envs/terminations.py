"""Identical hard body/ground geometry for the Torch and Warp real environments."""
import math
import torch
import warp as wp
from ..diff.kinematics import D5wKinematics

GEOMETRY = D5wKinematics()


def body_ground(env, minimum_clearance=0.005, limit_angle=math.radians(70)):
    d = env.scene['robot'].data
    t = env._d5w_tensor
    g = t(d.projected_gravity_b)
    row = -g
    clearance = t(d.root_pos_w)[:,2]+(row*row.new_tensor(GEOMETRY.base_center)).sum(-1)-(
        row.abs()*row.new_tensor(GEOMETRY.base_half)).sum(-1)
    if env.scene.cfg.height_scanner is not None:
        height = t(env.scene['height_scanner'].data.ray_hits_w)[:,93,2]
        clearance = torch.where(torch.isfinite(height), clearance - height, torch.full_like(clearance, float('inf')))
    return (clearance < minimum_clearance) | (-g[:,2] < math.cos(limit_angle))


@wp.kernel
def _body_ground(p: wp.array2d(dtype=float),g: wp.array2d(dtype=float),
                 hits: wp.array3d(dtype=float), rough: bool, center: wp.vec3,half: wp.vec3,margin: float,cos_limit: float,out: wp.array(dtype=wp.bool)):
    i=wp.tid()
    clearance=p[i,2]-g[i,0]*center[0]-g[i,1]*center[1]-g[i,2]*center[2]
    clearance-=wp.abs(g[i,0])*half[0]+wp.abs(g[i,1])*half[1]+wp.abs(g[i,2])*half[2]
    if rough:
        height = hits[i,93,2]
        if wp.isfinite(height):
            clearance -= height
        else:
            clearance = wp.inf
    out[i]=clearance<margin or -g[i,2]<cos_limit


def body_ground_warp(env,out,minimum_clearance=0.005,limit_angle=math.radians(70)):
    from basic_loco_lib.envs.basic.simulation.mdp_warp.d5w import _root_value, _terrain
    d=env.scene['robot'].data
    wp.launch(_body_ground,dim=env.num_envs,inputs=[_root_value(env,d,'root_pos_w'),_root_value(env,d,'projected_gravity_b'),_terrain(env),env.scene.cfg.height_scanner is not None,
        wp.vec3(*GEOMETRY.base_center),wp.vec3(*GEOMETRY.base_half),minimum_clearance,math.cos(limit_angle),out],device=env.device)


def terrain_scan_invalid(env):
    hits = env._d5w_tensor(env.scene['height_scanner'].data.ray_hits_w)
    return ~torch.isfinite(hits[:,93]).all(-1)


@wp.kernel
def _terrain_scan_invalid(hits: wp.array3d(dtype=float), out: wp.array(dtype=wp.bool)):
    i = wp.tid()
    out[i] = not (wp.isfinite(hits[i,93,0]) and wp.isfinite(hits[i,93,1]) and wp.isfinite(hits[i,93,2]))


def terrain_scan_invalid_warp(env, out):
    from basic_loco_lib.envs.basic.simulation.mdp_warp.d5w import _terrain
    wp.launch(_terrain_scan_invalid, dim=env.num_envs, inputs=[_terrain(env), out], device=env.device)


# The adapter explicitly chooses body_ground_warp; prevent a second automatic swap.
from isaaclab_experimental.envs.frontend import WarpFrontend
if __name__ not in WarpFrontend.WARP_ROOT_PREFIXES:
    WarpFrontend.WARP_ROOT_PREFIXES += (__name__,)
