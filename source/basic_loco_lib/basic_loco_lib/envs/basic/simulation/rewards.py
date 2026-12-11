"""D5W simulator reward entry points shared by PPO and SuperMimic.

Each named reward supports both manager APIs:
  standard: reward(env, **params) -> Tensor
  Warp:     reward(env, out, **params) writes the output buffer.
Task configurations set the reward weights.
"""
import functools
import inspect
import torch
import warp as wp
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse, yaw_quat
from isaaclab_experimental.envs.frontend import WarpFrontend
from basic_loco_lib.envs.basic.simulation.mdp.d5w import tensor, terrain_heights
from basic_loco_lib.envs.basic.simulation import mdp_warp as _warp_core
from basic_loco_lib.envs.basic.simulation.mdp_warp import d5w as _warp_d5w
from basic_loco_lib.envs.basic.simulation.mdp_warp.rewards import _wp
from basic_loco_lib.envs.basic.simulation.mdp_warp.d5w import _terrain
from .posture import (
    FLAT_HEIGHT_RANGE, COMMAND_EPS, CONTACT_FORCE_THRESHOLD, TIPTOE_DOWNWARD_SPEED_ALLOWANCE,
    stand_still_penalty, foot_below_penalty, stumble_penalty,
    tiptoe_penalty, wheel_brake_penalty,
)


def warp_callback(function):
    """Expose a required output argument to Warp's signature validator.

    The standard manager materializes optional defaults into params; Warp
    supplies its output buffer positionally. A per-callback signature prevents
    out=None from being inserted twice, while both use the same reward body.
    """
    callback = functools.partial(function)
    functools.update_wrapper(callback, function)
    signature = inspect.signature(function)
    callback.__signature__ = signature.replace(parameters=[
        parameter.replace(default=inspect.Parameter.empty) if name == "out" else parameter
        for name, parameter in signature.parameters.items()
    ])
    return callback


# Existing rewards: formulas are kept identical to the shared D5W/Isaac Lab terms.

def tracking_lin_vel(env, out=None):
    if out is not None:
        return _warp_d5w.tracking_lin_vel(env, out)
    error = env.command_manager.get_command('base_velocity')[:, :2] - tensor(env.scene['robot'].data.root_lin_vel_b)[:, :2]
    return torch.exp(-error.square().sum(-1) / 0.25)


def tracking_ang_vel(env, out=None):
    if out is not None:
        return _warp_d5w.tracking_ang_vel(env, out)
    error = env.command_manager.get_command('base_velocity')[:, 2] - tensor(env.scene['robot'].data.root_ang_vel_b)[:, 2]
    return torch.exp(-error.square() / 0.25)


def lin_vel_z_l2(env, out=None, *, asset_cfg=SceneEntityCfg('robot')):
    """Penalize z-axis base linear velocity using L2 squared kernel."""
    if out is not None:
        return _warp_core.lin_vel_z_l2(env, out, asset_cfg=asset_cfg)
    asset = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b.torch[:, 2])


def ang_vel_xy_l2(env, out=None, *, asset_cfg=SceneEntityCfg('robot')):
    """Penalize xy-axis base angular velocity using L2 squared kernel."""
    if out is not None:
        return _warp_core.ang_vel_xy_l2(env, out, asset_cfg=asset_cfg)
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b.torch[:, :2]), dim=1)


def flat_orientation_l2(env, out=None, *, asset_cfg=SceneEntityCfg('robot')):
    """Penalize non-flat base orientation using L2 squared kernel.

    This is computed by penalizing the xy-components of the projected gravity vector.
    """
    if out is not None:
        return _warp_core.flat_orientation_l2(env, out, asset_cfg=asset_cfg)
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.projected_gravity_b.torch[:, :2]), dim=1)


def roll(env, out=None):
    if out is not None:
        return _warp_d5w.roll(env, out)
    return tensor(env.scene['robot'].data.projected_gravity_b)[:, 1].abs()


def base_height(env, out=None, *, target_height):
    if out is not None:
        return _warp_d5w.base_height(env, out, target_height=target_height)
    height = (tensor(env.scene['robot'].data.root_pos_w)[:, 2:3] - terrain_heights(env)).mean(-1)
    return (height - target_height).abs()


def gait_contact_slip(env, out=None, *, asset_cfg):
    if out is not None:
        return _warp_d5w.gait_contact_slip(env, out, asset_cfg=asset_cfg)
    data = env.scene[asset_cfg.name].data
    velocity = tensor(data.body_lin_vel_w)[:, asset_cfg.body_ids]
    quat = yaw_quat(tensor(data.root_quat_w)).unsqueeze(1).expand(-1, velocity.shape[1], -1)
    side = quat_apply_inverse(quat, velocity)[..., 1]
    probability = env.command_manager.get_term('base_velocity').contact_probability
    return (probability * (1 - torch.exp(-side.square() / 0.8 ** 2))).sum(-1)


def gait_swing_force(env, out=None, *, sensor_cfg):
    if out is not None:
        return _warp_d5w.gait_swing_force(env, out, sensor_cfg=sensor_cfg)
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids]
    probability = env.command_manager.get_term('base_velocity').contact_probability
    return ((1 - probability) * (1 - torch.exp(-forces.square().sum(-1) / 20.0 ** 2))).sum(-1)


def joint_vel_l2(env, out=None, *, asset_cfg=SceneEntityCfg('robot')):
    """Penalize joint velocities on the articulation using L2 squared kernel.

    .. note::
        Only the joints configured in :attr:`asset_cfg.joint_ids` will have their joint velocities
        contribute to the term.
    """
    if out is not None:
        return _warp_core.joint_vel_l2(env, out, asset_cfg=asset_cfg)
    asset = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel.torch[:, asset_cfg.joint_ids]), dim=1)


def joint_acceleration(env, out=None, *, asset_cfg):
    if out is not None:
        return _warp_d5w.joint_acceleration(env, out, asset_cfg=asset_cfg)
    previous = env.command_manager.get_term('base_velocity').previous_joint_velocity
    velocity = tensor(env.scene[asset_cfg.name].data.joint_vel)
    return ((velocity[:, asset_cfg.joint_ids] - previous[:, asset_cfg.joint_ids]) / env.step_dt).square().sum(-1)


def commanded_torque(env, out=None, *, asset_cfg):
    if out is not None:
        return _warp_d5w.commanded_torque(env, out, asset_cfg=asset_cfg)
    return tensor(env.scene[asset_cfg.name].data.computed_torque)[:, asset_cfg.joint_ids].square().sum(-1)


def positive_power(env, out=None, *, asset_cfg):
    if out is not None:
        return _warp_d5w.positive_power(env, out, asset_cfg=asset_cfg)
    data = env.scene[asset_cfg.name].data
    return (tensor(data.joint_vel)[:, asset_cfg.joint_ids] * tensor(data.computed_torque)[:, asset_cfg.joint_ids]).clamp(min=0).sum(-1)


def action_change(env, out=None, *, start, end, linear_tail=False):
    if out is not None:
        return _warp_d5w.action_change(env, out, start=start, end=end, linear_tail=linear_tail)
    current = getattr(env, 'd5w_raw_actions', env.action_manager.action)
    previous = getattr(env, 'd5w_previous_actions', env.action_manager.prev_action)
    delta = tensor(current)[:, start:end] - tensor(previous)[:, start:end]
    magnitude = delta.abs()
    penalty = magnitude.square().clamp(max=4.0)
    if linear_tail:
        penalty = torch.where(magnitude <= 2.0, penalty, 4.0 * magnitude - 4.0)
    return penalty.sum(-1)


def gym_collision(env, out=None, *, sensor_cfg, threshold):
    if out is not None:
        return _warp_d5w.gym_collision(env, out, sensor_cfg=sensor_cfg, threshold=threshold)
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_forces_w)
    return (forces[:, sensor_cfg.body_ids].norm(dim=-1) > threshold).float().sum(-1)


def undesired_contacts(env, out=None, *, threshold, sensor_cfg):
    """Penalize undesired contacts as the number of violations that are above a threshold."""
    if out is not None:
        return _warp_core.undesired_contacts(env, out, threshold=threshold, sensor_cfg=sensor_cfg)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_normal_forces_w_history.torch
    is_contact = torch.max(torch.linalg.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] > threshold
    return torch.sum(is_contact, dim=1)


def cbf_limits(env, out=None, *, asset_cfg, upper=False):
    if out is not None:
        return _warp_d5w.cbf_limits(env, out, asset_cfg=asset_cfg, upper=upper)
    data = env.scene[asset_cfg.name].data
    q = tensor(data.joint_pos)[:, asset_cfg.joint_ids]
    v = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
    bounds = tensor(data.soft_joint_pos_limits)[:, asset_cfg.joint_ids]
    margin = -v + 30.0 * (bounds[..., 1] - q) if upper else v + 30.0 * (q - bounds[..., 0])
    return (-margin).clamp(min=0).sum(-1)


def heading_hip_pos(env, out=None, *, asset_cfg):
    """Penalize hip deviation, fading out for lateral/turning commands."""
    if out is not None:
        return _warp_d5w.heading_hip_pos(env, out, asset_cfg=asset_cfg)
    data = env.scene[asset_cfg.name].data
    command = tensor(env.command_manager.get_command('base_velocity'))
    error = tensor(data.joint_pos)[:, asset_cfg.joint_ids] - tensor(data.default_joint_pos)[:, asset_cfg.joint_ids]
    scale = (1.0 - command[:, 1].abs() * 2.5).clamp(0.0, 1.0)
    scale *= (1.0 - command[:, 2].abs() * 1.5).clamp(0.0, 1.0)
    return error.abs().sum(-1) * scale


# Five WM posture/contact rewards. Each has its own native Warp kernel.

@wp.func
def _flat_ground(heights: wp.array3d(dtype=float), i: int, maximum_range: float):
    low = float(1.e9)
    high = float(-1.e9)
    for k in range(heights.shape[1]):
        low = wp.min(low, heights[i, k, 2])
        high = wp.max(high, heights[i, k, 2])
    return high - low < maximum_range


@wp.kernel
def _stand_still(
    position: wp.array2d(dtype=float), default_position: wp.array2d(dtype=float),
    command: wp.array2d(dtype=float), heights: wp.array3d(dtype=float),
    joints: wp.array(dtype=int), flat_range: float, command_eps: float,
    out: wp.array(dtype=float),
):
    i = wp.tid()
    value = float(0.0)
    if (_flat_ground(heights, i, flat_range) and wp.abs(command[i,0]) < command_eps
            and wp.abs(command[i,1]) < command_eps and wp.abs(command[i,2]) < command_eps):
        for k in range(12):
            j = joints[k]
            value += wp.abs(position[i, j] - default_position[i, j])
    out[i] = value


def stand_still(env, out=None, *, asset_cfg, sensor_cfg=None):
    """Leg-pose L1 error when all commanded velocities are near zero on flat ground."""
    data = env.scene[asset_cfg.name].data
    if out is None:
        ids = asset_cfg.joint_ids[:12]
        return stand_still_penalty(
            tensor(data.joint_pos)[:, ids], tensor(data.default_joint_pos)[:, ids],
            tensor(env.command_manager.get_command("base_velocity")), terrain_heights(env),
        )
    wp.launch(
        _stand_still, dim=env.num_envs,
        inputs=[_wp(data.joint_pos), _wp(data.default_joint_pos),
                _wp(env.command_manager.get_command("base_velocity")), _terrain(env),
                asset_cfg.joint_ids_wp, FLAT_HEIGHT_RANGE, COMMAND_EPS, out],
        device=env.device,
    )


@wp.kernel
def _foot_right_below_thigh(
    pose: wp.array2d(dtype=wp.transformf), command: wp.array2d(dtype=float),
    heights: wp.array3d(dtype=float), bodies: wp.array(dtype=int),
    flat_range: float, command_eps: float, out: wp.array(dtype=float),
):
    i = wp.tid()
    value = float(0.0)
    if (_flat_ground(heights, i, flat_range) and wp.abs(command[i, 1]) < command_eps
            and wp.abs(command[i, 2]) < command_eps):
        for k in range(4):
            foot = wp.transform_get_translation(pose[i, bodies[k]])
            thigh = wp.transform_get_translation(pose[i, bodies[k + 4]])
            value += wp.abs(foot[0] - thigh[0]) + wp.abs(foot[1] - thigh[1])
    out[i] = value


def foot_right_below_thigh(env, out=None, *, asset_cfg, sensor_cfg=None):
    """Foot/thigh world-XY L1 error on locally flat terrain, relaxed for lateral/yaw commands."""
    data = env.scene[asset_cfg.name].data
    if out is None:
        position = tensor(data.body_link_pos_w)[:, asset_cfg.body_ids]
        return foot_below_penalty(
            position[:, :4], position[:, 4:],
            tensor(env.command_manager.get_command("base_velocity")), terrain_heights(env),
        )
    wp.launch(
        _foot_right_below_thigh, dim=env.num_envs,
        inputs=[data.body_link_pose_w.warp,
                _wp(env.command_manager.get_command("base_velocity")), _terrain(env),
                asset_cfg.body_ids_wp, FLAT_HEIGHT_RANGE, COMMAND_EPS, out],
        device=env.device,
    )


@wp.kernel
def _stumble(forces: wp.array3d(dtype=float), feet: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    value = float(0.0)
    for k in range(4):
        j = feet[k]
        horizontal = wp.sqrt(forces[i, j, 0] * forces[i, j, 0] + forces[i, j, 1] * forces[i, j, 1])
        if horizontal > 5.0 * wp.abs(forces[i, j, 2]):
            value = 1.0
    out[i] = value


def stumble(env, out=None, *, sensor_cfg, asset_cfg=None):
    """Any wheel with horizontal force greater than five times its vertical force."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w
    if out is None:
        return stumble_penalty(tensor(forces)[:, sensor_cfg.body_ids])
    wp.launch(_stumble, dim=env.num_envs,
              inputs=[_wp(forces), sensor_cfg.body_ids_wp, out], device=env.device)


@wp.kernel
def _tiptoe_L2(
    forces: wp.array3d(dtype=float), previous_vz: wp.array2d(dtype=float),
    feet: wp.array(dtype=int), force_threshold: float, downward_allowance: float, out: wp.array(dtype=float),
):
    i = wp.tid()
    value = float(0.0)
    for k in range(4):
        j = feet[k]
        force = wp.vec3(forces[i, j, 0], forces[i, j, 1], forces[i, j, 2])
        if wp.dot(force, force) > force_threshold * force_threshold:
            velocity = wp.max(-previous_vz[i, k] - downward_allowance, 0.0)
            value += velocity * velocity
    out[i] = value


def tiptoe_L2(env, out=None, *, sensor_cfg, asset_cfg=None):
    """Previous downward foot speed squared, gated by current measured contact."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w
    if out is None:
        return tiptoe_penalty(env._wm_previous_foot_vz, tensor(forces)[:, sensor_cfg.body_ids])
    wp.launch(_tiptoe_L2, dim=env.num_envs,
              inputs=[_wp(forces), _wp(env._wm_previous_foot_vz), sensor_cfg.body_ids_wp,
                      CONTACT_FORCE_THRESHOLD, TIPTOE_DOWNWARD_SPEED_ALLOWANCE, out], device=env.device)


@wp.kernel
def _wheel_brake(
    velocity: wp.array2d(dtype=float), command: wp.array2d(dtype=float),
    joints: wp.array(dtype=int), command_eps: float, out: wp.array(dtype=float),
):
    i = wp.tid()
    value = float(0.0)
    if wp.abs(command[i, 0]) < command_eps:
        for k in range(4):
            index = k
            if joints.shape[0] == 16:
                index = k + 12
            value += wp.abs(velocity[i, joints[index]])
    out[i] = value


def wheel_brake(env, out=None, *, asset_cfg, sensor_cfg=None):
    """Wheel-speed L1 penalty when commanded forward speed is small."""
    data = env.scene[asset_cfg.name].data
    if out is None:
        return wheel_brake_penalty(
            tensor(data.joint_vel)[:, asset_cfg.joint_ids[12:] if len(asset_cfg.joint_ids) == 16 else asset_cfg.joint_ids],
            tensor(env.command_manager.get_command("base_velocity")),
        )
    wp.launch(_wheel_brake, dim=env.num_envs,
              inputs=[_wp(data.joint_vel), _wp(env.command_manager.get_command("base_velocity")),
                      asset_cfg.joint_ids_wp, COMMAND_EPS, out], device=env.device)






# Every entry above accepts Warp's output-buffer API as well as the standard API.
if __name__ not in WarpFrontend.WARP_ROOT_PREFIXES:
    WarpFrontend.WARP_ROOT_PREFIXES += (__name__,)


__all__ = ('tracking_lin_vel', 'tracking_ang_vel', 'lin_vel_z_l2', 'ang_vel_xy_l2', 'flat_orientation_l2', 'roll', 'base_height', 'gait_contact_slip', 'gait_swing_force', 'joint_vel_l2', 'joint_acceleration', 'commanded_torque', 'positive_power', 'action_change', 'gym_collision', 'undesired_contacts', 'cbf_limits', 'heading_hip_pos', 'stand_still', 'foot_right_below_thigh', 'stumble', 'tiptoe_L2', 'wheel_brake')
