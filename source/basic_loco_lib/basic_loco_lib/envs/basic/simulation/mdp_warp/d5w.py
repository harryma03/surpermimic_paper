"""Warp kernels matching the standard D5W wheel-leg rewards."""
import warp as wp

from .rewards import _wp


@wp.kernel
def _gym_contacts(forces: wp.array3d(dtype=float), ids: wp.array(dtype=int),
                  threshold: float, out: wp.array(dtype=float)):
    i = wp.tid()
    count = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        f = wp.vec3(forces[i, j, 0], forces[i, j, 1], forces[i, j, 2])
        if wp.length(f) > threshold:
            count += 1.0
    out[i] = count


def gym_collision(env, out, sensor_cfg, threshold):
    wp.launch(_gym_contacts, dim=env.num_envs,
              inputs=[_wp(env.scene.sensors[sensor_cfg.name].data.net_forces_w),
                      sensor_cfg.body_ids_wp, threshold, out], device=env.device)


@wp.kernel
def _gym_contact_done(forces: wp.array3d(dtype=float), ids: wp.array(dtype=int),
                      threshold: float, out: wp.array(dtype=bool)):
    i = wp.tid()
    contact = bool(False)
    for k in range(ids.shape[0]):
        j = ids[k]
        if wp.length(wp.vec3(forces[i, j, 0], forces[i, j, 1], forces[i, j, 2])) > threshold:
            contact = True
    out[i] = contact


def gym_base_contact(env, out, sensor_cfg, threshold):
    wp.launch(_gym_contact_done, dim=env.num_envs,
              inputs=[_wp(env.scene.sensors[sensor_cfg.name].data.net_forces_w),
                      sensor_cfg.body_ids_wp, threshold, out], device=env.device)


@wp.kernel
def _heading_hip_pos(position: wp.array2d(dtype=float), default_position: wp.array2d(dtype=float),
                     command: wp.array2d(dtype=float), ids: wp.array(dtype=int),
                     out: wp.array(dtype=float)):
    i = wp.tid()
    error = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        error += wp.abs(position[i, j] - default_position[i, j])
    scale = wp.clamp(1.0 - wp.abs(command[i, 1]) * 2.5, 0.0, 1.0)
    scale *= wp.clamp(1.0 - wp.abs(command[i, 2]) * 1.5, 0.0, 1.0)
    out[i] = error * scale


def heading_hip_pos(env, out, asset_cfg):
    data = env.scene[asset_cfg.name].data
    wp.launch(_heading_hip_pos, dim=env.num_envs,
              inputs=[_wp(data.joint_pos), _wp(data.default_joint_pos),
                      _wp(env.command_manager.get_command("base_velocity")), asset_cfg.joint_ids_wp, out],
              device=env.device)


@wp.kernel
def _positive_power(velocity: wp.array2d(dtype=float), torque: wp.array2d(dtype=float),
                    ids: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        total += wp.max(velocity[i, j] * torque[i, j], 0.0)
    out[i] = total


def positive_power(env, out, asset_cfg):
    data = env.scene[asset_cfg.name].data
    wp.launch(_positive_power, dim=env.num_envs,
              inputs=[_wp(data.joint_vel), _wp(data.computed_torque), asset_cfg.joint_ids_wp, out],
              device=env.device)


@wp.kernel
def _action_change(action: wp.array2d(dtype=float), previous: wp.array2d(dtype=float),
                   start: int, end: int, linear_tail: bool, out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for j in range(start, end):
        delta = action[i, j] - previous[i, j]
        total += wp.min(delta * delta, 4.0)
        if linear_tail:
            total += 4.0 * wp.max(wp.abs(delta) - 2.0, 0.0)
    out[i] = total


def action_change(env, out, start, end, linear_tail=False):
    wp.launch(_action_change, dim=env.num_envs,
              inputs=[_wp(getattr(env, "d5w_raw_actions", env.action_manager.action)),
                      _wp(getattr(env, "d5w_previous_actions", env.action_manager.prev_action)), start, end, linear_tail, out],
              device=env.device)


@wp.kernel
def _cbf_limits(position: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float),
                bounds: wp.array3d(dtype=float), ids: wp.array(dtype=int),
                upper: bool, out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        margin = velocity[i, j] + 30.0 * (position[i, j] - bounds[i, j, 0])
        if upper:
            margin = -velocity[i, j] + 30.0 * (bounds[i, j, 1] - position[i, j])
        total += wp.max(-margin, 0.0)
    out[i] = total


def cbf_limits(env, out, asset_cfg, upper=False):
    data = env.scene[asset_cfg.name].data
    wp.launch(_cbf_limits, dim=env.num_envs,
              inputs=[_wp(data.joint_pos), _wp(data.joint_vel), _wp(data.soft_joint_pos_limits),
                      asset_cfg.joint_ids_wp, upper, out], device=env.device)


@wp.kernel
def _lateral_slip(velocity: wp.array3d(dtype=float), quaternion: wp.array2d(dtype=float),
                  forces: wp.array4d(dtype=float), body_ids: wp.array(dtype=int),
                  sensor_ids: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    # Isaac Lab quaternion storage is wxyz. Rotate world velocity by -yaw.
    w = quaternion[i, 0]
    x = quaternion[i, 1]
    y = quaternion[i, 2]
    z = quaternion[i, 3]
    yaw = wp.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    total = float(0.0)
    for k in range(body_ids.shape[0]):
        body = body_ids[k]
        sensor = sensor_ids[k]
        side = -wp.sin(yaw) * velocity[i, body, 0] + wp.cos(yaw) * velocity[i, body, 1]
        peak_squared = float(0.0)
        for h in range(forces.shape[1]):
            norm_squared = float(0.0)
            for axis in range(3):
                norm_squared += forces[i, h, sensor, axis] * forces[i, h, sensor, axis]
            peak_squared = wp.max(peak_squared, norm_squared)
        if peak_squared > 1.0:
            total += 1.0 - wp.exp(-side * side / (0.8 * 0.8))
    out[i] = total


def lateral_slip(env, out, asset_cfg, sensor_cfg):
    data = env.scene[asset_cfg.name].data
    sensor = env.scene.sensors[sensor_cfg.name]
    wp.launch(_lateral_slip, dim=env.num_envs,
              inputs=[_body_velocity(env, data), _root_value(env, data, "root_quat_w"),
                      _wp(sensor.data.net_forces_w_history), asset_cfg.body_ids_wp,
                      sensor_cfg.body_ids_wp, out], device=env.device)


@wp.kernel
def _copy_matrix(value: wp.array2d(dtype=float), out: wp.array2d(dtype=float)):
    i, j = wp.tid()
    out[i, j] = value[i, j]


def _copy(value, out, env):
    wp.launch(_copy_matrix, dim=out.shape, inputs=[_wp(value), out], device=env.device)


def gait_observation(env, out):
    _copy(env.command_manager.get_term("base_velocity").gait_obs, out, env)


def last_action(env, out):
    env._ensure_d5w_state()
    _copy(env.d5w_raw_actions, out, env)


@wp.kernel
def _joint_position(q: wp.array2d(dtype=float), default_position: wp.array2d(dtype=float),
                    assembly: wp.array2d(dtype=float), ids: wp.array(dtype=int),
                    wheel_mask: wp.array(dtype=int), steps: wp.array(dtype=wp.int64), seed: int,
                    noisy: bool, policy: bool, out: wp.array2d(dtype=float)):
    i, k = wp.tid()
    j = ids[k]
    value = q[i, j] - default_position[i, j]
    if policy:
        value += assembly[i, j]
    if noisy:
        state = wp.rand_init(seed + i * 16 + k, int(steps[i]))
        value += wp.randf(state, -0.01, 0.01)
    if wheel_mask[j] != 0:
        value = 0.0
    out[i, k] = value


def joint_position(env, out, asset_cfg, noisy=False):
    env._ensure_d5w_state()
    policy = noisy
    noisy = noisy and env.cfg.observations.policy.enable_corruption
    robot = env.scene[asset_cfg.name]
    if not hasattr(robot, "_d5w_wheel_mask"):
        from basic_loco_lib.robots.d5w.config import WHEEL_NAMES
        robot._d5w_wheel_mask = wp.array([int(name in WHEEL_NAMES) for name in robot.joint_names], dtype=int, device=env.device)
    wp.launch(_joint_position, dim=out.shape, inputs=[_wp(robot.data.joint_pos),
        _wp(robot.data.default_joint_pos), _wp(robot.d5w_assembly_error), asset_cfg.joint_ids_wp,
        robot._d5w_wheel_mask, env._episode_length_buf_wp, int(env.cfg.seed or 0), noisy, policy, out], device=env.device)


@wp.kernel
def _gravity(value: wp.array2d(dtype=float), steps: wp.array(dtype=wp.int64), seed: int,
             noisy: bool, out: wp.array2d(dtype=float)):
    i = wp.tid()
    v = wp.vec3(value[i, 0], value[i, 1], value[i, 2])
    if noisy:
        state = wp.rand_init(seed + i, int(steps[i]))
        v += wp.vec3(wp.randf(state, -0.05, 0.05), wp.randf(state, -0.05, 0.05), wp.randf(state, -0.05, 0.05))
        v = wp.normalize(v)
    for j in range(3):
        out[i, j] = v[j]


def gravity(env, out, noisy=False):
    noisy = noisy and env.cfg.observations.policy.enable_corruption
    wp.launch(_gravity, dim=env.num_envs, inputs=[_root_value(env, env.scene["robot"].data, "projected_gravity_b"),
        env._episode_length_buf_wp, int(env.cfg.seed or 0) + 101, noisy, out], device=env.device)


@wp.kernel
def _gym_height_lookup(root: wp.array2d(dtype=float), quaternion: wp.array2d(dtype=float),
                       heights: wp.array2d(dtype=float), minimum_x: float, minimum_y: float,
                       horizontal_scale: float, vertical_scale: float,
                       out: wp.array3d(dtype=float)):
    i, j = wp.tid()
    # Match Gym's x-outer/y-inner measured_points ordering and integer lookup.
    x = float(j // 11 - 8) / 10.0
    y = float(j % 11 - 5) / 10.0
    w, qx, qy, qz = quaternion[i, 0], quaternion[i, 1], quaternion[i, 2], quaternion[i, 3]
    yaw = wp.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    world_x = root[i, 0] + wp.cos(yaw) * x - wp.sin(yaw) * y
    world_y = root[i, 1] + wp.sin(yaw) * x + wp.cos(yaw) * y
    ix = wp.clamp(int((world_x - minimum_x) / horizontal_scale), 0, heights.shape[0] - 1)
    iy = wp.clamp(int((world_y - minimum_y) / horizontal_scale), 0, heights.shape[1] - 1)
    out[i, j, 0] = world_x
    out[i, j, 1] = world_y
    out[i, j, 2] = heights[ix, iy] * vertical_scale


def _terrain(env):
    terrain = env.scene.terrain
    if hasattr(terrain, "gym_height_samples"):
        if not hasattr(env, "_d5w_gym_hits"):
            env._d5w_gym_hits = wp.zeros((env.num_envs, 187, 3), device=env.device)
        cfg = env.cfg.scene.terrain.terrain_generator
        data = env.scene["robot"].data
        wp.launch(_gym_height_lookup, dim=(env.num_envs, 187),
            inputs=[_root_value(env, data, "root_pos_w"), _root_value(env, data, "root_quat_w"),
                    _wp(terrain.gym_height_samples), *terrain.gym_grid_min,
                    cfg.horizontal_scale, cfg.vertical_scale, env._d5w_gym_hits], device=env.device)
        return env._d5w_gym_hits
    if env.scene.cfg.height_scanner is not None:
        return _wp(env.scene["height_scanner"].data.ray_hits_w)
    if not hasattr(env, "_d5w_flat_hits"):
        env._d5w_flat_hits = wp.zeros((env.num_envs, 1, 3), device=env.device)
    return env._d5w_flat_hits


@wp.kernel
def _height_observation(root: wp.array2d(dtype=float), hits: wp.array3d(dtype=float), out: wp.array2d(dtype=float)):
    i, j = wp.tid()
    height = hits[i, j, 2]
    if not wp.isfinite(height):
        height = 0.0
    out[i, j] = wp.clamp(root[i, 2] - height - 0.5, -1.0, 1.0) * 5.0


def height_observation(env, out):
    wp.launch(_height_observation, dim=out.shape,
              inputs=[_root_value(env, env.scene["robot"].data, "root_pos_w"), _terrain(env), out], device=env.device)


@wp.kernel
def _height_reward(root: wp.array2d(dtype=float), hits: wp.array3d(dtype=float), target: float,
                   out: wp.array(dtype=float)):
    i = wp.tid()
    mean_height = float(0.0)
    for j in range(hits.shape[1]):
        height = hits[i, j, 2]
        if not wp.isfinite(height):
            height = 0.0
        mean_height += root[i, 2] - height
    out[i] = wp.abs(mean_height / float(hits.shape[1]) - target)


def base_height(env, out, target_height):
    wp.launch(_height_reward, dim=env.num_envs,
              inputs=[_root_value(env, env.scene["robot"].data, "root_pos_w"), _terrain(env), target_height, out], device=env.device)


@wp.kernel
def _below_terrain(root: wp.array2d(dtype=float), hits: wp.array3d(dtype=float), out: wp.array(dtype=bool)):
    i = wp.tid()
    mean_height = float(0.0)
    for j in range(hits.shape[1]):
        height = hits[i, j, 2]
        if not wp.isfinite(height):
            height = 0.0
        mean_height += root[i, 2] - height
    out[i] = mean_height < 0.0


def below_terrain(env, out):
    wp.launch(_below_terrain, dim=env.num_envs,
              inputs=[_root_value(env, env.scene["robot"].data, "root_pos_w"), _terrain(env), out], device=env.device)


@wp.kernel
def _gym_time_out(steps: wp.array(dtype=wp.int64), maximum: int, out: wp.array(dtype=bool)):
    i = wp.tid()
    out[i] = steps[i] > maximum


def gym_time_out(env, out):
    wp.launch(_gym_time_out, dim=env.num_envs,
              inputs=[env._episode_length_buf_wp, int(env.max_episode_length), out], device=env.device)


@wp.kernel
def _boundary(root: wp.array2d(dtype=float), x: float, y: float, out: wp.array(dtype=bool)):
    i = wp.tid()
    out[i] = wp.abs(root[i, 0]) > x or wp.abs(root[i, 1]) > y


def terrain_boundary(env, out):
    cfg = env.cfg.scene.terrain.terrain_generator
    if cfg is None:
        out.zero_()
        return
    x = cfg.size[0] * cfg.num_rows / 2.0 + cfg.border_width
    y = cfg.size[1] * cfg.num_cols / 2.0 + cfg.border_width
    if hasattr(env.scene.terrain, "gym_height_samples"):
        x -= 2.0
        y -= 2.0
    wp.launch(_boundary, dim=env.num_envs, inputs=[_root_value(env, env.scene["robot"].data, "root_pos_w"), x, y, out], device=env.device)


@wp.kernel
def _roll(gravity: wp.array2d(dtype=float), out: wp.array(dtype=float)):
    i = wp.tid()
    out[i] = wp.abs(gravity[i, 1])


def roll(env, out):
    wp.launch(_roll, dim=env.num_envs, inputs=[_root_value(env, env.scene["robot"].data, "projected_gravity_b"), out], device=env.device)


@wp.kernel
def _tracking(command: wp.array2d(dtype=float), velocity: wp.array2d(dtype=float), angular: bool,
               out: wp.array(dtype=float)):
    i = wp.tid()
    error = float(0.0)
    if angular:
        error = (command[i, 2] - velocity[i, 2]) ** 2.0
    else:
        for j in range(2):
            error += (command[i, j] - velocity[i, j]) ** 2.0
    out[i] = wp.exp(-error / 0.25)


def tracking_lin_vel(env, out):
    wp.launch(_tracking, dim=env.num_envs, inputs=[_wp(env.command_manager.get_command("base_velocity")),
        _root_value(env, env.scene["robot"].data, "root_lin_vel_b"), False, out], device=env.device)


def tracking_ang_vel(env, out):
    wp.launch(_tracking, dim=env.num_envs, inputs=[_wp(env.command_manager.get_command("base_velocity")),
        _root_value(env, env.scene["robot"].data, "root_ang_vel_b"), True, out], device=env.device)


@wp.kernel
def _acceleration(velocity: wp.array2d(dtype=float), previous: wp.array2d(dtype=float), dt: float,
                   ids: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        total += ((velocity[i, j] - previous[i, j]) / dt) ** 2.0
    out[i] = total


def joint_acceleration(env, out, asset_cfg):
    wp.launch(_acceleration, dim=env.num_envs, inputs=[_wp(env.scene[asset_cfg.name].data.joint_vel),
        _wp(env.command_manager.get_term("base_velocity").previous_joint_velocity), env.step_dt,
        asset_cfg.joint_ids_wp, out], device=env.device)


@wp.kernel
def _torque(torque: wp.array2d(dtype=float), ids: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for k in range(ids.shape[0]):
        total += torque[i, ids[k]] ** 2.0
    out[i] = total


def commanded_torque(env, out, asset_cfg):
    wp.launch(_torque, dim=env.num_envs, inputs=[_wp(env.scene[asset_cfg.name].data.computed_torque),
        asset_cfg.joint_ids_wp, out], device=env.device)


@wp.kernel
def _gait_slip(velocity: wp.array3d(dtype=float), quaternion: wp.array2d(dtype=float),
               probability: wp.array2d(dtype=float), ids: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    w = quaternion[i, 0]
    x = quaternion[i, 1]
    y = quaternion[i, 2]
    z = quaternion[i, 3]
    yaw = wp.atan2(2.0*(w*z+x*y), 1.0-2.0*(y*y+z*z))
    total = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        side = -wp.sin(yaw)*velocity[i, j, 0] + wp.cos(yaw)*velocity[i, j, 1]
        total += probability[i, k] * (1.0 - wp.exp(-side*side/(0.8*0.8)))
    out[i] = total


def gait_contact_slip(env, out, asset_cfg):
    data = env.scene[asset_cfg.name].data
    wp.launch(_gait_slip, dim=env.num_envs, inputs=[_body_velocity(env, data), _root_value(env, data, "root_quat_w"),
        _wp(env.command_manager.get_term("base_velocity").contact_probability), asset_cfg.body_ids_wp, out], device=env.device)


@wp.kernel
def _gait_force(forces: wp.array3d(dtype=float), probability: wp.array2d(dtype=float),
                ids: wp.array(dtype=int), out: wp.array(dtype=float)):
    i = wp.tid()
    total = float(0.0)
    for k in range(ids.shape[0]):
        j = ids[k]
        magnitude = float(0.0)
        for axis in range(3):
            magnitude += forces[i, j, axis] * forces[i, j, axis]
        total += (1.0-probability[i, k]) * (1.0-wp.exp(-magnitude/(20.0*20.0)))
    out[i] = total


def gait_swing_force(env, out, sensor_cfg):
    wp.launch(_gait_force, dim=env.num_envs,
        inputs=[_wp(env.scene.sensors[sensor_cfg.name].data.net_forces_w),
            _wp(env.command_manager.get_term("base_velocity").contact_probability), sensor_cfg.body_ids_wp, out], device=env.device)


@wp.kernel
def _root_value_kernel(pose: wp.array(dtype=wp.transformf), velocity: wp.array(dtype=wp.spatial_vectorf),
                       gravity: wp.array(dtype=wp.vec3f), mode: int, out: wp.array2d(dtype=float)):
    i = wp.tid()
    rotation = wp.transform_get_rotation(pose[i])
    value = wp.vec3(0.0)
    if mode == 0:
        value = wp.transform_get_translation(pose[i])
    elif mode == 1:
        out[i, 0] = rotation[3]
        for j in range(3):
            out[i, j+1] = rotation[j]
    elif mode == 2:
        value = wp.quat_rotate_inv(rotation, wp.spatial_top(velocity[i]))
    elif mode == 3:
        value = wp.quat_rotate_inv(rotation, wp.spatial_bottom(velocity[i]))
    else:
        value = wp.quat_rotate_inv(rotation, wp.normalize(gravity[i]))
    if mode != 1:
        for j in range(3):
            out[i, j] = value[j]


def _root_value(env, data, name):
    # Test fixtures may expose plain tensors. Real simulation must use Tier 1
    # buffers; lazy derived properties cannot safely replay inside CUDA graphs.
    if not hasattr(data, "root_link_pose_w"):
        return _wp(getattr(data, name))
    names = ("root_pos_w", "root_quat_w", "root_lin_vel_b", "root_ang_vel_b", "projected_gravity_b")
    if not hasattr(env, "_d5w_root_state"):
        env._d5w_root_state = {key: wp.zeros((env.num_envs, 4 if key == "root_quat_w" else 3),
                                            device=env.device) for key in names}
    buffers = env._d5w_root_state
    wp.launch(_root_value_kernel, dim=env.num_envs,
        inputs=[data.root_link_pose_w.warp, data.root_com_vel_w.warp, data.GRAVITY_VEC_W.warp,
                names.index(name), buffers[name]], device=env.device)
    return buffers[name]


@wp.kernel
def _body_velocity_kernel(velocity: wp.array2d(dtype=wp.spatial_vectorf), out: wp.array3d(dtype=float)):
    i, j = wp.tid()
    v = wp.spatial_top(velocity[i, j])
    for axis in range(3):
        out[i, j, axis] = v[axis]


def _body_velocity(env, data):
    if not hasattr(data, "body_com_vel_w"):
        return _wp(data.body_lin_vel_w)
    value = data.body_com_vel_w.warp
    if not hasattr(env, "_d5w_body_velocity"):
        env._d5w_body_velocity = wp.zeros((*value.shape, 3), device=env.device)
    wp.launch(_body_velocity_kernel, dim=value.shape, inputs=[value, env._d5w_body_velocity], device=env.device)
    return env._d5w_body_velocity
