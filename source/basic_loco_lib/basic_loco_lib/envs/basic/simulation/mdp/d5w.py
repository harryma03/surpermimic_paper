"""Wheel-leg terms shared by the PhysX and Newton standard tasks."""
import torch
import warp as wp
from isaaclab.utils.math import quat_apply_inverse, yaw_quat


def tensor(value):
    return value if isinstance(value, torch.Tensor) else wp.to_torch(value)


def positive_power(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    return (tensor(data.joint_vel)[:, asset_cfg.joint_ids]
            * tensor(data.computed_torque)[:, asset_cfg.joint_ids]).clamp(min=0).sum(-1)


def action_change(env, start, end):
    current = getattr(env, "d5w_raw_actions", env.action_manager.action)
    previous = getattr(env, "d5w_previous_actions", env.action_manager.prev_action)
    delta = tensor(current)[:, start:end] - tensor(previous)[:, start:end]
    return delta.square().clamp(max=4.0).sum(-1)


def lateral_slip(env, asset_cfg, sensor_cfg):
    data = env.scene[asset_cfg.name].data
    velocity = tensor(data.body_lin_vel_w)[:, asset_cfg.body_ids]
    quat = yaw_quat(tensor(data.root_quat_w)).unsqueeze(1).expand(-1, velocity.shape[1], -1)
    sideways = quat_apply_inverse(quat, velocity)[..., 1]
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_forces_w_history)
    contact = forces[:, :, sensor_cfg.body_ids].norm(dim=-1).amax(dim=1) > 1.0
    return (contact * (1.0 - torch.exp(-sideways.square() / 0.8**2))).sum(-1)


def cbf_limits(env, asset_cfg, upper=False):
    data = env.scene[asset_cfg.name].data
    q = tensor(data.joint_pos)[:, asset_cfg.joint_ids]
    v = tensor(data.joint_vel)[:, asset_cfg.joint_ids]
    bounds = tensor(data.soft_joint_pos_limits)[:, asset_cfg.joint_ids]
    margin = -v + 30.0 * (bounds[..., 1] - q) if upper else v + 30.0 * (q - bounds[..., 0])
    return (-margin).clamp(min=0).sum(-1)


def gait_observation(env):
    return env.command_manager.get_term("base_velocity").gait_obs


def joint_position(env, asset_cfg, noisy=False):
    env._ensure_d5w_state()
    policy = noisy
    noisy = noisy and env.cfg.observations.policy.enable_corruption
    robot = env.scene[asset_cfg.name]
    result = tensor(robot.data.joint_pos) - tensor(robot.data.default_joint_pos)
    if policy and hasattr(robot, "d5w_assembly_error"):
        result += robot.d5w_assembly_error
    if noisy:
        result += torch.empty_like(result).uniform_(-0.01, 0.01)
    result[:, env.d5w_wheel_ids] = 0.0
    return result[:, asset_cfg.joint_ids]


def gravity(env, noisy=False):
    noisy = noisy and env.cfg.observations.policy.enable_corruption
    value = tensor(env.scene["robot"].data.projected_gravity_b)
    if noisy:
        value = torch.nn.functional.normalize(value + torch.empty_like(value).uniform_(-0.05, 0.05), dim=-1)
    return value


def terrain_heights(env):
    compatible = getattr(env.cfg.commands.base_velocity, "gym_compatibility", False)
    key = (getattr(env, "_sim_step_counter", 0), getattr(env, "_d5w_height_revision", 0))
    if compatible and getattr(env, "_d5w_height_cache_key", None) == key:
        return env._d5w_height_cache
    value = _terrain_heights_uncached(env)
    if compatible:
        env._d5w_height_cache = value
        env._d5w_height_cache_key = key
    return value


def _terrain_heights_uncached(env):
    terrain = env.scene.terrain
    if hasattr(terrain, "gym_height_samples"):
        from isaaclab.utils.math import quat_apply_yaw
        if not hasattr(env, "_d5w_height_points"):
            x = torch.tensor([i / 10 for i in range(-8, 9)], device=env.device)
            y = torch.tensor([i / 10 for i in range(-5, 6)], device=env.device)
            xx, yy = torch.meshgrid(x, y, indexing="ij")
            env._d5w_height_points = torch.stack((xx.flatten(), yy.flatten(), torch.zeros(187, device=env.device)), -1)
        data = env.scene["robot"].data
        points = quat_apply_yaw(tensor(data.root_quat_w)[:, None].expand(-1, 187, -1).contiguous(),
                                env._d5w_height_points[None].expand(env.num_envs, -1, -1).contiguous())
        points += tensor(data.root_pos_w)[:, None]
        cfg = env.cfg.scene.terrain.terrain_generator
        minimum = points.new_tensor(terrain.gym_grid_min)
        indices = ((points[..., :2] - minimum) / cfg.horizontal_scale).long()
        heights = terrain.gym_height_samples
        return heights[indices[..., 0].clamp(0, heights.shape[0] - 1),
                       indices[..., 1].clamp(0, heights.shape[1] - 1)] * cfg.vertical_scale
    if env.scene.cfg.height_scanner is None:
        return torch.zeros(env.num_envs, 1, device=env.device)
    hits = tensor(env.scene["height_scanner"].data.ray_hits_w)[..., 2]
    return torch.nan_to_num(hits, nan=0.0, posinf=0.0, neginf=0.0)


def height_observation(env):
    height = tensor(env.scene["robot"].data.root_pos_w)[:, 2:3] - terrain_heights(env)
    return (height - 0.5).clamp(-1, 1) * 5.0


def base_height(env, target_height):
    height = (tensor(env.scene["robot"].data.root_pos_w)[:, 2:3] - terrain_heights(env)).mean(-1)
    return (height - target_height).abs()


def below_terrain(env):
    return (tensor(env.scene["robot"].data.root_pos_w)[:, 2:3] - terrain_heights(env)).mean(-1) < 0.0


def gym_time_out(env):
    return env.episode_length_buf > env.max_episode_length


def gym_collision(env, sensor_cfg, threshold):
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_forces_w)
    return (forces[:, sensor_cfg.body_ids].norm(dim=-1) > threshold).float().sum(-1)


def gym_base_contact(env, sensor_cfg, threshold):
    return gym_collision(env, sensor_cfg, threshold) > 0


def terrain_boundary(env):
    terrain = env.scene.terrain
    generator = env.cfg.scene.terrain.terrain_generator
    if generator is None:
        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    position = tensor(env.scene["robot"].data.root_pos_w)
    # Isaac Lab centers the generated grid on world origin.
    extent_x = generator.size[0] * generator.num_rows / 2.0 + generator.border_width
    extent_y = generator.size[1] * generator.num_cols / 2.0 + generator.border_width
    if hasattr(terrain, "gym_height_samples"):
        extent_x -= 2.0
        extent_y -= 2.0
    return (position[:, 0].abs() > extent_x) | (position[:, 1].abs() > extent_y)


def roll(env):
    return tensor(env.scene["robot"].data.projected_gravity_b)[:, 1].abs()


def tracking_lin_vel(env):
    error = env.command_manager.get_command("base_velocity")[:, :2] - tensor(env.scene["robot"].data.root_lin_vel_b)[:, :2]
    return torch.exp(-error.square().sum(-1) / 0.25)


def tracking_ang_vel(env):
    error = env.command_manager.get_command("base_velocity")[:, 2] - tensor(env.scene["robot"].data.root_ang_vel_b)[:, 2]
    return torch.exp(-error.square() / 0.25)


def joint_acceleration(env, asset_cfg):
    previous = env.command_manager.get_term("base_velocity").previous_joint_velocity
    velocity = tensor(env.scene[asset_cfg.name].data.joint_vel)
    return ((velocity[:, asset_cfg.joint_ids] - previous[:, asset_cfg.joint_ids]) / env.step_dt).square().sum(-1)


def commanded_torque(env, asset_cfg):
    return tensor(env.scene[asset_cfg.name].data.computed_torque)[:, asset_cfg.joint_ids].square().sum(-1)


def gait_contact_slip(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    velocity = tensor(data.body_lin_vel_w)[:, asset_cfg.body_ids]
    quat = yaw_quat(tensor(data.root_quat_w)).unsqueeze(1).expand(-1, velocity.shape[1], -1)
    side = quat_apply_inverse(quat, velocity)[..., 1]
    probability = env.command_manager.get_term("base_velocity").contact_probability
    return (probability * (1 - torch.exp(-side.square() / 0.8**2))).sum(-1)


def gait_swing_force(env, sensor_cfg):
    forces = tensor(env.scene.sensors[sensor_cfg.name].data.net_forces_w)[:, sensor_cfg.body_ids]
    probability = env.command_manager.get_term("base_velocity").contact_probability
    return ((1-probability) * (1-torch.exp(-forces.square().sum(-1) / 20.0**2))).sum(-1)


def last_action(env):
    env._ensure_d5w_state()
    return env.d5w_raw_actions


def heading_hip_pos(env, asset_cfg):
    """Penalize hip deviation, fading out for lateral/turning commands."""
    data = env.scene[asset_cfg.name].data
    command = tensor(env.command_manager.get_command("base_velocity"))
    error = tensor(data.joint_pos)[:, asset_cfg.joint_ids] - tensor(data.default_joint_pos)[:, asset_cfg.joint_ids]
    scale = (1.0 - command[:, 1].abs() * 2.5).clamp(0.0, 1.0)
    scale *= (1.0 - command[:, 2].abs() * 1.5).clamp(0.0, 1.0)
    return error.abs().sum(-1) * scale
