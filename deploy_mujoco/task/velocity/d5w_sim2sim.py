"""Wheel-legged sim2sim for current basic_loco_lib PPO and WM exports.

No Isaac Lab imports: only MuJoCo, NumPy, PyYAML and the policy runtime.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import time

import mujoco
import numpy as np
import yaml

CONFIG = Path(__file__).resolve().parent / "d5w_evt3/d5w_evt3.yaml"
TITATIT_CONFIG = CONFIG.parent.parent / "titatit/titatit.yaml"
JOINT_NAMES = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
               for joint in ("hip", "thigh", "calf")] + [
                   f"{leg}_foot_joint" for leg in ("FL", "FR", "RL", "RR")]
TERM_DIMS = (3, 3, 3, 16, 16, 16, 4)
WALKING_JOINT_ORDER = np.array([0, 1, 2, 12, 3, 4, 5, 13, 6, 7, 8, 14, 9, 10, 11, 15])
TRAINING_JOINT_ORDER = np.argsort(WALKING_JOINT_ORDER)


class Policy:
    def __init__(self, path, layout, history):
        self.layout = layout
        self.size = sum(TERM_DIMS) * history
        if path.suffix == ".onnx":
            import onnxruntime as ort
            self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            inputs = self.session.get_inputs()
            if len(inputs) != 1 or len(inputs[0].shape) != 2:
                raise ValueError("Expected a single [batch, observation] policy input")
            self.input = inputs[0].name
            if isinstance(inputs[0].shape[1], int) and inputs[0].shape[1] != self.size:
                raise ValueError(f"Expected {self.size} policy inputs, got {inputs[0].shape}")
            if self.input == "walking_obs_history":
                if layout != "auto":
                    raise ValueError("Walking ONNX requires --history-layout auto")
                self.layout = "walking"
            elif layout == "auto":
                if self.input not in ("obs_history", "obs"):
                    raise ValueError("Unknown ONNX input layout; pass --history-layout explicitly")
                self.layout = "frame" if self.input == "obs_history" else "term"
        else:
            import torch
            self.torch = torch
            self.session = torch.jit.load(str(path), map_location="cpu").eval()
            if self.session.forward.schema.arguments[1].name == "walking_obs_history":
                if layout != "auto":
                    raise ValueError("Walking TorchScript requires --history-layout auto")
                self.layout = "walking"
            elif layout == "auto":
                self.layout = "term"
        direction = "newest first" if self.layout == "walking" else "oldest first"
        print(f"Policy: {path}\nInput: {self.size}, {self.layout} layout, {direction}")

    def __call__(self, history):
        if self.layout == "walking":
            frames = history[::-1].copy()
            for start in (9, 25, 41):
                frames[:, start:start + 16] = frames[:, start + WALKING_JOINT_ORDER]
            obs = frames.reshape(1, -1)
        elif self.layout == "frame":
            obs = history.reshape(1, -1)
        else:
            obs = np.concatenate([part.reshape(-1) for part in np.split(
                history, np.cumsum(TERM_DIMS)[:-1], axis=1)])[None]
        obs = obs.astype(np.float32)
        if hasattr(self, "torch"):
            with self.torch.inference_mode():
                result = self.session(self.torch.from_numpy(obs)).numpy()
        else:
            result = self.session.run(None, {self.input: obs})[0]
        if result.shape != (1, 16) or not np.isfinite(result).all():
            raise ValueError(f"Expected finite policy actions with shape (1, 16), got {result.shape}")
        return result[0, TRAINING_JOINT_ORDER] if self.layout == "walking" else result[0]


class Gait:
    def __init__(self, cfg, rng):
        self.cfg, self.rng = cfg, rng
        self.phase = rng.random()
        self.frequency, self.offset = cfg["gait_frequency"], cfg["gait_offset"]
        self.zero_time = 0.0

    def update(self, command, dt):
        self.zero_time = self.zero_time + dt if (np.abs(command[1:]) < 0.1).all() else 0.0
        if self.frequency < 0.1 and self.zero_time < 0.1:
            self.phase = self.cfg["phi_contact"] * self.rng.integers(0, 2)
            self.frequency, self.offset = self.cfg["gait_frequency"], self.cfg["gait_offset"]
        elif self.frequency > 0.1 and self.zero_time > 0.5:
            self.phase = self.cfg["phi_contact"] * self.rng.uniform(0.4, 0.6)
            self.frequency, self.offset = 0.0, 0.0
        self.phase = (self.phase + dt * self.frequency) % 1.0

    def observation(self):
        phase = np.array([self.phase, (self.phase + self.offset) % 1.0])
        phi = self.cfg["phi_contact"]
        phase = np.where(phase <= phi, 0.5 * phase / phi, 0.5 + 0.5 * (phase - phi) / (1 - phi))
        return np.concatenate((np.sin(2 * np.pi * phase), np.cos(2 * np.pi * phase)))


def motor_effort(effort, velocity, *, limit=None, speed=None, stall=None):
    """Same rated clamp and speed-dependent DC envelope as D5wDCMotor."""
    if limit is None:
        limit = np.array([150.] * 12 + [18.] * 4)
        speed = np.array([31.4] * 12 + [51.3] * 4)
        stall = np.array([212.] * 12 + [25.7] * 4)
    velocity = np.clip(velocity, -speed * (1 + limit / stall), speed * (1 + limit / stall))
    upper = np.maximum(np.minimum(stall * (1 - velocity / speed), limit), 0)
    lower = np.minimum(np.maximum(stall * (-1 - velocity / speed), -limit), 0)
    return np.clip(np.clip(effort, -limit, limit), lower, upper)


def body_velocity(model, data, body):
    """Angular and COM linear velocity in the link frame, as in Isaac Lab.

    mjOBJ_BODY with flg_local=1 uses the principal-inertia frame (ximat),
    not the link frame (xmat). Query world vectors and rotate explicitly.
    """
    world = np.zeros(6)
    mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, world, 0)
    inverse = data.xmat[body].reshape(3, 3).T
    return np.concatenate((inverse @ world[:3], inverse @ world[3:]))


def main(argv=None, *, default_terrain='flat', default_keyboard=False,
         default_duration=30., wm_only=False, default_map_tiles=5):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, required=True, help="Exported ONNX or TorchScript policy (not a training checkpoint)")
    parser.add_argument("--config", type=Path, help="Override the robot deployment configuration")
    parser.add_argument("--robot", choices=("d5w", "titatit"), help="Robot name for policies without export metadata")
    parser.add_argument("--xml", type=Path, help="Optional custom MuJoCo terrain/model")
    parser.add_argument("--history-layout", choices=("auto", "frame", "term"), default="auto")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--duration", type=float, default=default_duration)
    from d5w_rough_terrain import TERRAINS, build_rough_model, height_at
    parser.add_argument('--terrain', choices=TERRAINS, default=default_terrain)
    parser.add_argument('--difficulty', type=float, default=.3, help='Terrain difficulty in [0, 1]')
    parser.add_argument('--map-tiles',type=int,default=None,help=f'playground only:5/7/9 tiles per side,8m per tile; default {default_map_tiles}')
    parser.add_argument('--stair-heights-cm',type=float,nargs=4,default=(5,10,12,15),metavar=('H1','H2','H3','H4'),help='playground only:four stair heights in cm,default5 10 12 15')
    parser.add_argument('--keyboard', action=argparse.BooleanOptionalAction, default=default_keyboard)
    parser.add_argument("--command", type=float, nargs=3, default=(0., 0., 0.), metavar=("VX", "VY", "WZ"))
    parser.add_argument("--start-position", type=float, nargs=2, metavar=("X", "Y"), help="Spawn x/y on the test map")
    parser.add_argument("--start-yaw", type=float, default=0., help="Spawn heading in radians")
    parser.add_argument("--course-distance", type=float, help="Required forward progress along initial heading for course completion")
    parser.add_argument("--delay", type=int, choices=(0, 1, 2), default=0, help="Action delay in policy steps")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--report", type=Path, help="Write rollout summary JSON")
    parser.add_argument("--eval-warmup", type=float, default=2., help="Exclude initial seconds from evaluation metrics")
    parser.add_argument("--reward-profile", choices=("flat", "rough"), help="Reward weights of the training task; defaults to entry type")
    parser.add_argument("--reward-env", type=Path, help="Saved training env.yaml; automatically searched beside the policy run")
    parser.add_argument("--terminate-on-failure", action="store_true", help="Stop at base contact >1N, below terrain or map exit; reward includes final control step")
    args = parser.parse_args(argv)
    if not np.isfinite(args.eval_warmup) or args.eval_warmup < 0 or args.eval_warmup >= args.duration:
        parser.error("--eval-warmup must be nonnegative and shorter than --duration")
    metadata_path = args.policy.resolve().parent / "metadata.json"
    metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
    task = metadata.get("task", "")
    if wm_only and not metadata:
        parser.error("WM rough entry requires exported metadata.json beside the policy")
    if wm_only and "-Rough-WM" not in task:
        parser.error("Expected a Rough-WM export")
    if "Vision" in task or metadata.get("observation_dim", 366) != 366 or metadata.get("history", 6) != 6:
        parser.error("Only blind 366D, six-frame actor exports are supported")
    exported_robot = "titatit" if task.startswith("Titatit-") else "d5w" if task.startswith("D5W-EVT3-") else None
    if args.robot and exported_robot and args.robot != exported_robot:
        parser.error("The selected robot differs from the policy export")
    robot = args.robot or exported_robot or "d5w"
    config_path = args.config or (TITATIT_CONFIG if robot == "titatit" else CONFIG)
    cfg = yaml.safe_load(config_path.read_text())
    if cfg["obs_history_length"] != 6:
        parser.error("Blind evaluation requires six 61D proprioceptive frames")
    wheel_action_mode = cfg.get("wheel_action_mode", "velocity")
    export_wheel_mode = metadata.get("wheel_action_mode", wheel_action_mode)
    if not args.config and robot == "titatit" and export_wheel_mode == "velocity_dc":
        wheel_action_mode = cfg["wheel_action_mode"] = export_wheel_mode
    if export_wheel_mode != wheel_action_mode:
        parser.error("Export wheel controller differs from the deployment configuration")
    if wheel_action_mode == "velocity_dc":
        envelope = metadata.get("wheel_dc_envelope", cfg.get("wheel_dc_envelope"))
        if (not isinstance(envelope, (list, tuple)) or len(envelope) != 2
                or not np.isfinite(envelope).all() or min(envelope) <= 0):
            parser.error("velocity_dc requires positive wheel no-load speed and stall effort")
        cfg["wheel_dc_envelope"] = envelope
        wheel_no_load_speed, wheel_stall_effort = envelope
    for key in ("default_joint_pos", "leg_position_scale", "wheel_velocity_scale",
                "wheel_position_offset_scale", "leg_kp", "leg_kd", "wheel_kp", "wheel_kd", "effort_limits"):
        if metadata.get(key) is not None:
            cfg[key] = metadata[key]
    previous_weight = metadata.get("action_filter_previous_weight", cfg.get("action_filter_previous_weight", 0.0))
    if not 0 <= previous_weight < 1:
        parser.error("Action filter previous weight must be in [0, 1)")
    if previous_weight:
        cfg["action_filter_previous_weight"] = previous_weight
    if "dt" in metadata and not np.isclose(metadata["dt"], cfg["simulation_dt"] * cfg["control_decimation"]):
        parser.error("Export control timestep differs from deployment configuration")
    if "controller_dt" in metadata and not np.isclose(metadata["controller_dt"], cfg["simulation_dt"]):
        parser.error("Export physics timestep differs from deployment configuration")
    reward_env = args.reward_env
    if reward_env is None:
        run = args.policy.resolve().parent.parent
        reward_env = next((p for p in (run/"env.yaml", run/"params/env.yaml") if p.is_file()), None)
    if not np.isfinite(args.duration) or args.duration <= 0:
        parser.error("--duration must be finite and positive")
    # Validate before float32 conversion: e.g. float32(1.6) exceeds the float64 bound.
    command = np.array(args.command, dtype=np.float64)
    bounds = np.array([cfg["command_ranges"][axis] for axis in ("vx", "vy", "wz")])
    if not np.isfinite(command).all() or (command < bounds[:, 0]).any() or (command > bounds[:, 1]).any():
        parser.error("--command is outside the configured command ranges")
    command = command.astype(np.float32)
    if not np.isfinite(args.difficulty) or not 0 <= args.difficulty <= 1:
        parser.error('--difficulty must be between 0 and 1')
    if args.terrain=='playground':
        if args.map_tiles is None:
            args.map_tiles=default_map_tiles
        from d5w_rough_terrain import playground_options
        try:playground_options(args.map_tiles,args.stair_heights_cm)
        except ValueError as error:parser.error(str(error))
    elif args.map_tiles is not None or tuple(args.stair_heights_cm)!=(5,10,12,15):
        parser.error('--map-tiles and --stair-heights-cm require --terrain playground')
    if args.xml and args.terrain != 'flat':
        parser.error('--xml and generated --terrain are mutually exclusive; use --terrain flat with a custom XML')
    scene = args.xml or config_path.resolve().parent / cfg['xml_path']
    terrain_heights, terrain_info = None, dict(type='flat' if not args.xml else 'custom_xml')
    if args.terrain == 'flat':
        model = mujoco.MjModel.from_xml_path(str(scene))
    else:
        options=(dict(map_tiles=args.map_tiles,stair_heights_cm=args.stair_heights_cm) if args.terrain=='playground' else {})
        model, terrain_heights, terrain_info = build_rough_model(scene,args.terrain,args.difficulty,args.seed,**options)
    model.opt.timestep = cfg["simulation_dt"]
    data = mujoco.MjData(model)
    joint_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES])
    root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "root")
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    if (joint_ids < 0).any() or root < 0 or body < 0:
        raise ValueError("Model must contain the configured joints, free root and base_link")
    qids, vids = model.jnt_qposadr[joint_ids], model.jnt_dofadr[joint_ids]
    aids = []
    for jid in joint_ids:
        matches = np.flatnonzero((model.actuator_trnid[:, 0] == jid) &
                                (model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT))
        if len(matches) != 1:
            raise ValueError("Expected exactly one direct motor per joint")
        aids.append(matches[0])
    rq = model.jnt_qposadr[root]
    default = np.array(cfg["default_joint_pos"])
    initial_pos = np.array(cfg['initial_pos'], dtype=float)
    if args.start_position is not None:
        initial_pos[:2] = args.start_position
    else:
        initial_pos[1] += terrain_info.get('default_spawn_y_offset', 0.)
    if not np.isfinite(initial_pos).all() or not np.isfinite(args.start_yaw):
        parser.error("Spawn position and heading must be finite")
    if args.course_distance is not None and (not np.isfinite(args.course_distance) or args.course_distance <= 0):
        parser.error("--course-distance must be positive")
    if terrain_heights is not None:
        xmin,xmax,ymin,ymax = terrain_info['extent']
        if not (xmin+.4 < initial_pos[0] < xmax-.4 and ymin+.4 < initial_pos[1] < ymax-.4):
            parser.error("Spawn must be at least 0.4m inside the finite terrain map")
    initial_quat = [np.cos(args.start_yaw/2),0.,0.,np.sin(args.start_yaw/2)]
    if terrain_heights is not None:
        initial_pos[2] += height_at(terrain_heights, *initial_pos[:2])
    data.qpos[rq:rq + 3] = initial_pos
    data.qpos[rq + 3:rq + 7] = initial_quat
    data.qpos[qids] = default
    mujoco.mj_forward(model, data)
    history_len = cfg["obs_history_length"]
    policy = Policy(args.policy.resolve(), args.history_layout, history_len)
    gait = Gait(cfg, np.random.default_rng(args.seed))
    history = np.zeros((history_len, sum(TERM_DIMS)), dtype=np.float32)
    queue = np.zeros((3, 16), dtype=np.float32)
    action, delayed = np.zeros(16), np.zeros(16)
    decimation = cfg["control_decimation"]
    steps = int(np.ceil(args.duration / (model.opt.timestep*decimation))) * decimation
    heights, clearances, tilts, speeds, commands, tracking_errors, max_torque = [], [], [], [], [], [], 0.
    from d5w_metrics import EvaluationMetrics
    metrics = EvaluationMetrics(model, body, args.eval_warmup)
    reward_flat = (args.reward_profile or ("rough" if "-Rough-WM" in task or default_terrain != "flat" else "flat")) == "flat"
    from d5w_rewards import reward_settings, RewardEvaluator, contact_probability, contact_forces
    settings = reward_settings(
        "flat" if reward_flat else "rough", reward_env,
        target_height=metadata.get("base_height_target", cfg.get("base_height_target", .482)),
        leg_action_rate_linear_tail=metadata.get("leg_action_rate_linear_tail", False),
    )
    reward_flat = 'orientation' in settings['weights'] and settings['weights']['orientation'] != 0
    evaluator = RewardEvaluator(model, body, joint_ids, default, settings, terrain_heights, bool(args.xml))
    # The gait feeding policy observations and reward probabilities must agree.
    if reward_env is not None:
        saved = yaml.load(reward_env.read_text(), Loader=yaml.BaseLoader)['commands']['base_velocity']
        for key in ('gait_frequency', 'gait_offset', 'phi_contact'):
            cfg[key] = float(saved[key])
        gait = Gait(cfg, np.random.default_rng(args.seed))
    leg_scale = np.asarray(cfg["leg_position_scale"])
    leg_limit, wheel_limit = cfg.get("effort_limits", (150., 18.))
    effort_limits = np.repeat((leg_limit, wheel_limit), (12, 4))
    trajectory = []
    failure_reason = None
    failure_time = None
    rollout_full_return = rollout_raw_return = rollout_non_task_return = 0.
    previous_velocity = np.zeros(16)
    action_delta = np.zeros(16)
    probability = contact_probability(gait, settings['cdf_sigma'])
    resets, fresh_history, physics_steps = 0, True, 0
    since_reset_steps = 0
    with ExitStack() as stack:
        viewer = panel = None
        if not args.headless:
            import mujoco.viewer as mj_viewer
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from tools.velocity_command_panel import VelocityCommandPanel
            panel = stack.enter_context(VelocityCommandPanel(
                command, cfg["command_ranges"], keyboard=args.keyboard))
            viewer = stack.enter_context(mj_viewer.launch_passive(model, data))
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid, viewer.cam.distance = body, 3.0
            viewer.cam.azimuth, viewer.cam.elevation = 135, -20
        for step in range(steps):
            start = time.monotonic()
            if viewer and (not viewer.is_running() or not panel.running):
                break
            if step % decimation == 0:
                if panel:
                    command[:] = panel.read()
                    if not panel.running:
                        break
                    if panel.consume_reset():
                        mujoco.mj_resetData(model, data)
                        data.qpos[rq:rq+3] = initial_pos
                        data.qpos[rq+3:rq+7] = initial_quat
                        data.qpos[qids] = default
                        mujoco.mj_forward(model, data)
                        action[:], delayed[:], queue[:] = 0, 0, 0
                        gait = Gait(cfg, np.random.default_rng(args.seed))
                        fresh_history = True
                        resets += 1
                        since_reset_steps = 0
                        metrics.active = False
                        previous_velocity[:] = 0.
                command *= np.abs(command) > 0.1
                if step:
                    gait.update(command, model.opt.timestep * decimation)
                velocity = body_velocity(model, data, body)
                gravity = data.xmat[body].reshape(3, 3).T @ np.array([0., 0., -1.])
                relative = data.qpos[qids] - default
                relative[12:] = 0  # Wheel angle is unobserved during training.
                frame = np.clip(np.concatenate((command * [2, 2, .25], velocity[:3] * .25,
                    gravity, relative, data.qvel[vids] * .05, action, gait.observation())), -100, 100)
                if fresh_history:
                    history[:] = frame  # Isaac Lab fills reset history with the first sample.
                    fresh_history = False
                else:
                    history[:-1] = history[1:]
                    history[-1] = frame
                previous_action = action.copy()
                action = np.clip(policy(history), -cfg["action_clip"], cfg["action_clip"])
                action_delta = action - previous_action
                probability = contact_probability(gait, settings["cdf_sigma"])
                queue[1:] = queue[:-1].copy()
                if previous_weight:
                    queue[0] = (1 - previous_weight) * action + previous_weight * previous_action
                else:
                    queue[0] = action
                delayed = queue[args.delay]
                heights.append(float(data.xpos[body, 2]))
                ground = height_at(terrain_heights, *data.xpos[body, :2]) if terrain_heights is not None else 0.
                clearances.append(float(data.xpos[body, 2] - ground))
                tilts.append(float(np.degrees(np.arccos(np.clip(-gravity[2], -1, 1)))))
                speeds.append(velocity[3:].tolist())
                commands.append(command.copy().tolist())
                tracking_errors.append((np.array([velocity[3], velocity[4], velocity[2]]) - command).tolist())
            q, v = data.qpos[qids], data.qvel[vids]
            effort = np.empty(16)
            leg_target = default[:12] + leg_scale * delayed[:12]
            effort[:12] = cfg["leg_kp"] * (leg_target - q[:12]) - cfg["leg_kd"] * v[:12]
            if wheel_action_mode == "pd_offset":
                wheel_offset = cfg["wheel_position_offset_scale"] * delayed[12:]
                effort[12:] = cfg["wheel_kp"] * wheel_offset - cfg["wheel_kd"] * v[12:]
            else:
                effort[12:] = cfg["wheel_kd"] * (cfg["wheel_velocity_scale"] * delayed[12:] - v[12:])
            computed_torque = np.clip(effort, -effort_limits, effort_limits)
            if wheel_action_mode == "velocity_dc":
                torque = computed_torque.copy()
                torque[12:] = motor_effort(
                    effort[12:], v[12:], limit=effort_limits[12:],
                    speed=wheel_no_load_speed, stall=wheel_stall_effort,
                )
            elif wheel_action_mode == "pd_offset":
                torque = computed_torque
            else:
                torque = motor_effort(effort, v)
            data.ctrl[aids] = torque
            max_torque = max(max_torque, float(np.abs(torque).max()))
            before_time = data.time
            power_velocity = v.copy()
            mujoco.mj_step(model, data)
            metrics.physics(model, data, since_reset_steps * model.opt.timestep, torque, power_velocity)
            physics_steps += 1
            since_reset_steps += 1
            if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
                raise RuntimeError("Nonfinite simulation state")
            if data.time < before_time + model.opt.timestep - 1e-8:
                raise RuntimeError("MuJoCo reset after an unstable simulation step")
            if (step + 1) % decimation == 0:
                # Synchronize derived poses/velocities/contact forces to integrated qpos/qvel.
                mujoco.mj_forward(model, data)
                velocity = body_velocity(model, data, body)
                gravity = data.xmat[body].reshape(3,3).T @ np.array([0.,0.,-1.])
                forces = contact_forces(model, data)
                ground = height_at(terrain_heights, *data.xpos[body,:2]) if terrain_heights is not None else 0.
                tilt = float(np.degrees(np.arccos(np.clip(-gravity[2],-1,1))))
                trajectory.append(dict(time=physics_steps*model.opt.timestep,
                    position=data.xpos[body].tolist(),ground_height=ground,tilt_degrees=tilt,
                    wheel_contacts=int(np.count_nonzero(np.linalg.norm(forces[evaluator.feet],axis=1)>1.))))
                dt = model.opt.timestep * decimation
                terms, error, clearance = evaluator.evaluate(data, velocity, command, gravity,
                    action_delta, previous_velocity, computed_torque, probability, forces, dt,
                    leg_target=leg_target)
                previous_velocity[:] = data.qvel[vids]
                elapsed = since_reset_steps * model.opt.timestep
                metrics.control(elapsed, terms, error, action_delta, dt, settings['only_positive_rewards'])
                raw = sum(terms.values())
                rollout_raw_return += raw*dt
                rollout_full_return += (max(raw,0.) if settings['only_positive_rewards'] else raw)*dt
                rollout_non_task_return += sum(v for k,v in terms.items() if k not in ('tracking_lin_vel','tracking_ang_vel'))*dt
                reason = None
                if np.linalg.norm(forces[body]) > 1.:
                    reason = 'base_contact_above_1N'
                elif clearance < 0.:
                    reason = 'below_terrain'
                elif terrain_heights is not None:
                    xmin,xmax,ymin,ymax = terrain_info['extent']
                    x,y = data.xpos[body,:2]
                    if not (xmin <= x <= xmax and ymin <= y <= ymax):
                        reason = 'finite_map_exit'
                if reason and failure_reason is None:
                    failure_reason, failure_time = reason, physics_steps * model.opt.timestep
                if reason and args.terminate_on_failure:
                    break
            if viewer:
                viewer.sync()
                time.sleep(max(0, model.opt.timestep - (time.monotonic() - start)))
    report = dict(policy=str(args.policy.resolve()), history_layout=policy.layout, simulated_seconds=float(data.time),
                  command=command.tolist(), delay_steps=args.delay, min_base_height=min(heights, default=None),
                  final_base_height=float(data.xpos[body, 2]), mean_body_velocity=np.mean(speeds, axis=0).tolist() if speeds else None,
                  max_abs_torque=max_torque, warning_counts=data.warning.number.tolist())
    report.update(terrain=terrain_info, resets=resets, control_samples=len(commands),
                  total_simulated_seconds=physics_steps*model.opt.timestep,
                  mean_command=np.mean(commands, axis=0).tolist() if commands else None,
                  tracking_mae=np.abs(tracking_errors).mean(axis=0).tolist() if tracking_errors else None,
                  tracking_rmse=np.sqrt(np.square(tracking_errors).mean(axis=0)).tolist() if tracking_errors else None,
                  tracking_order=['vx', 'vy', 'wz'],
                  min_base_height_above_terrain=min(clearances, default=None),
                  max_tilt_degrees=max(tilts, default=None),
                  posture_failure=bool(any(h < .2 for h in clearances) or any(t > 70 for t in tilts)),
                  posture_failure_rule='diagnostic only: base origin height above terrain <0.2m or tilt >70deg; not training contact-force termination')
    report["evaluation"] = metrics.report()
    report["evaluation"]["reward_profile"] = "flat" if reward_flat else "rough"
    report["reward_definition"] = settings
    report["control_protocol"] = dict(observation="blind proprioceptive 366D; no terrain/camera input",
        physics_dt=float(model.opt.timestep), control_dt=float(model.opt.timestep*decimation),
        config=cfg, seed=args.seed, requested_duration=args.duration, exploration=False)
    report["rollout_scores_including_warmup"] = dict(full_return=rollout_full_return,
        full_unclipped_return=rollout_raw_return, non_task_return=rollout_non_task_return)
    report["failure"] = dict(occurred=failure_reason is not None, reason=failure_reason,
                             first_time_seconds=failure_time, terminate_on_failure=args.terminate_on_failure)
    direction = np.array([np.cos(args.start_yaw), np.sin(args.start_yaw)])
    progress = [float((np.array(t['position'][:2])-initial_pos[:2]) @ direction) for t in trajectory]
    ground_initial = height_at(terrain_heights,*initial_pos[:2]) if terrain_heights is not None else 0.
    goal = args.course_distance
    report['course'] = dict(start_position=initial_pos.tolist(), start_yaw=args.start_yaw,
        required_progress_m=goal, final_forward_progress_m=progress[-1] if progress else 0.,
        max_forward_progress_m=max(progress,default=0.),
        ground_height_change_m=trajectory[-1]['ground_height']-ground_initial if trajectory else None,
        max_ground_rise_m=max((t['ground_height']-ground_initial for t in trajectory),default=0.),
        max_ground_drop_m=min((t['ground_height']-ground_initial for t in trajectory),default=0.),
        final_position=trajectory[-1]['position'] if trajectory else initial_pos.tolist(),
        completed=bool(goal is not None and progress and progress[-1]>=goal and failure_reason is None
                       and max(t['tilt_degrees'] for t in trajectory)<70. and trajectory[-1]['wheel_contacts']>=2),
        completion_rule='Final forward progress >= goal, no base/below-terrain/map failure, tilt never >=70deg and >=2 wheels contacting at finish; no automatic terrain type certification.')
    report['trajectory'] = trajectory
    report["evaluation"]["limitations"] = [
        "MuJoCo contact solver/forces and heightfield triangles differ from training collision pipeline.",
        "187-point yaw-only integer height lookup on generated grid; custom XML uses static downward rays.",
        "Soft limits derive from deployment MJCF; verify robot limits against the exported training model.",
        "No training randomization, curriculum, heading controller or command resampling. Fixed command test.",
        "Non-task removes only tracking_lin_vel and tracking_ang_vel; gait shaping remains included.",
        "Training log episode return is not directly comparable to post-warmup or unequal-duration rollout scores."]
    print(json.dumps(report, indent=2))
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
