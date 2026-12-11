"""D5W SuperMimic rewards and environments for flat and rough terrain."""

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg as Unoise

from basic_loco_lib.envs import mdp
from basic_loco_lib.envs.basic import BasicVelocityCriticObsCfg, BasicVelocityPolicyObsCfg
from basic_loco_lib.envs.basic.surpermimic.env_cfg import BasicWmRobotEnvCfg, configure_wm
from basic_loco_lib.envs.basic.simulation import rewards as wm_rewards
from basic_loco_lib.envs.basic.simulation.env_template import (
    ActionsCfg as BasicActionsCfg,
    CommandsCfg,
    EventCfg,
    RobotSceneCfg,
    TerminationsCfg as BasicTerminationsCfg,
    configure_flat_scene,
    make_scene,
)
from basic_loco_lib.envs.basic.simulation.mdp import d5w
from basic_loco_lib.envs.basic.simulation.mdp.d5w_command import D5wVelocityCommandCfg
from basic_loco_lib.envs.basic.simulation.mdp.d5w_events import gym_push_by_setting_velocity, gym_randomize_material
from basic_loco_lib.envs.basic.simulation.observations import D5wObservationsCfg
from basic_loco_lib.envs.basic.simulation.reward_cfg import CONTACTS, FEET, JOINTS, LEGS, WHEELS, D5wRewardsCfg
from basic_loco_lib.envs.basic.terrain_cfg import BASIC_ROUGH_TERRAIN_CFG
from basic_loco_lib.robots.d5w.config import LEG_NAMES, WHEEL_NAMES


# -----------------------------------------------------------------------------
# Shared D5W actions and observations
# -----------------------------------------------------------------------------


@configclass
class ActionsCfg(BasicActionsCfg):
    """Leg position and wheel velocity actions."""

    leg_position = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_NAMES,
        preserve_order=True, scale=0.5, use_default_offset=True)
    wheel_velocity = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=WHEEL_NAMES,
        preserve_order=True, scale=15.0, use_default_offset=False)


@configclass
class ObservationsCfg(D5wObservationsCfg):
    """Policy and critic observation groups in the D5W feature order."""

    @configclass
    class PolicyCfg(BasicVelocityPolicyObsCfg):
        """Proprioceptive input to the policy."""

        history_length = 6
        enable_corruption = True
        concatenate_terms = True

        velocity_commands: ObsTerm = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            scale=(2.0, 2.0, 0.25),
            clip=(-100.0, 100.0),
        )
        base_ang_vel: ObsTerm = ObsTerm(
            func=mdp.base_ang_vel,
            scale=0.25,
            clip=(-400.0, 400.0),
            noise=Unoise(n_min=-0.2, n_max=0.2),
        )
        projected_gravity: ObsTerm = ObsTerm(
            func=d5w.gravity,
            params={"noisy": True},
            clip=(-100.0, 100.0),
        )
        joint_pos_rel: ObsTerm = ObsTerm(
            func=d5w.joint_position,
            params={"asset_cfg": JOINTS, "noisy": True},
            clip=(-100.0, 100.0),
        )
        joint_vel_rel: ObsTerm = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": JOINTS},
            scale=0.05,
            clip=(-2000.0, 2000.0),
            noise=Unoise(n_min=-1.5, n_max=1.5),
        )
        last_action: ObsTerm = ObsTerm(func=d5w.last_action, clip=(-100.0, 100.0))
        gait_phase: ObsTerm = ObsTerm(func=d5w.gait_observation, clip=(-100.0, 100.0))

    @configclass
    class CriticCfg(BasicVelocityCriticObsCfg):
        """Single-frame critic observations including terrain heights."""

        history_length = 0
        enable_corruption = False
        concatenate_terms = True

        velocity_commands: ObsTerm = ObsTerm(
            func=mdp.generated_commands,
            params={"command_name": "base_velocity"},
            scale=(2.0, 2.0, 0.25),
        )
        base_ang_vel: ObsTerm = ObsTerm(func=mdp.base_ang_vel, scale=0.25)
        projected_gravity: ObsTerm = ObsTerm(func=d5w.gravity)
        joint_pos_rel: ObsTerm = ObsTerm(
            func=d5w.joint_position,
            params={"asset_cfg": JOINTS},
        )
        joint_vel_rel: ObsTerm = ObsTerm(
            func=mdp.joint_vel,
            params={"asset_cfg": JOINTS},
            scale=0.05,
        )
        last_action: ObsTerm = ObsTerm(func=d5w.last_action)
        gait_phase: ObsTerm = ObsTerm(func=d5w.gait_observation)
        base_lin_vel: ObsTerm = ObsTerm(func=mdp.base_lin_vel, scale=2.0)
        height_measurements: ObsTerm = ObsTerm(func=d5w.height_observation)

    policy: PolicyCfg = PolicyCfg()
    critic: CriticCfg = CriticCfg()


# -----------------------------------------------------------------------------
# Flat terrain
# -----------------------------------------------------------------------------


@configclass
class FlatCommandsCfg(CommandsCfg):
    """Velocity commands on flat ground."""

    base_velocity = D5wVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(8.0, 8.0),
        heading_command=False,
        rel_heading_envs=0.0,
        rel_standing_envs=0.2,
        heading_control_stiffness=0.5,
        ranges=D5wVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.6, 1.6),
            lin_vel_y=(-0.75, 0.75),
            ang_vel_z=(-1.5, 1.5),
            heading=None,
        ),
    )


@configclass
class FlatEventsCfg(EventCfg):
    """Startup, reset and interval randomization on flat ground."""

    physics_material = EventTerm(
        func=gym_randomize_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.0, 1.5),
            "dynamic_friction_range": (0.0, 1.5),
            "restitution_range": (0.1, 1.0),
            "num_buckets": 64,
        },
    )
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )
    link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!base_link$).*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.03, 0.03)},
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {},
            "velocity_range": {axis: (-0.5, 0.5) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": JOINTS,
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=gym_push_by_setting_velocity,
        mode="interval",
        interval_range_s=(15.0, 15.0),
        is_global_time=True,
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )


@configclass
class FlatRewardsCfg(D5wRewardsCfg):
    """Reward terms on flat ground."""

    lin_vel_z = RewTerm(func=wm_rewards.lin_vel_z_l2, weight=-1.0)
    ang_vel_xy = RewTerm(func=wm_rewards.ang_vel_xy_l2, weight=-0.05)
    tracking_lin_vel = RewTerm(func=wm_rewards.tracking_lin_vel, weight=1.5)
    tracking_ang_vel = RewTerm(func=wm_rewards.tracking_ang_vel, weight=0.75)
    base_height = RewTerm(func=wm_rewards.base_height, weight=-5.0, params={"target_height": 0.482})
    roll = RewTerm(func=wm_rewards.roll, weight=-0.2)
    gait_contact_slip = RewTerm(func=wm_rewards.gait_contact_slip, weight=-0.2, params={"asset_cfg": FEET})
    gait_swing_force = RewTerm(func=wm_rewards.gait_swing_force, weight=-0.2, params={"sensor_cfg": CONTACTS})
    dof_leg_vel = RewTerm(func=wm_rewards.joint_vel_l2, weight=-1e-4, params={"asset_cfg": LEGS})
    dof_wheel_vel = RewTerm(func=wm_rewards.joint_vel_l2, weight=-1e-4, params={"asset_cfg": WHEELS})
    dof_leg_acc = RewTerm(func=wm_rewards.joint_acceleration, weight=-2.5e-7, params={"asset_cfg": LEGS})
    dof_wheel_acc = RewTerm(func=wm_rewards.joint_acceleration, weight=-2.5e-7, params={"asset_cfg": WHEELS})
    leg_torques = RewTerm(func=wm_rewards.commanded_torque, weight=-2e-5, params={"asset_cfg": LEGS})
    wheel_torques = RewTerm(func=wm_rewards.commanded_torque, weight=-1e-3, params={"asset_cfg": WHEELS})
    leg_power = RewTerm(func=wm_rewards.positive_power, weight=-2e-4, params={"asset_cfg": LEGS})
    wheel_power = RewTerm(func=wm_rewards.positive_power, weight=-1e-3, params={"asset_cfg": WHEELS})
    leg_action_rate = RewTerm(func=wm_rewards.action_change, weight=-0.04, params={"start": 0, "end": 12})
    wheel_action_rate = RewTerm(func=wm_rewards.action_change, weight=-0.2, params={"start": 12, "end": 16})
    collision = RewTerm(
        func=wm_rewards.gym_collision,
        weight=-1.0,
        params={
            "threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", ".*_thigh_link", ".*_calf_link"]),
        },
    )
    cbf_lower_limits = RewTerm(func=wm_rewards.cbf_limits, weight=-0.05, params={"asset_cfg": JOINTS})
    cbf_upper_limits = RewTerm(func=wm_rewards.cbf_limits, weight=-0.05, params={"asset_cfg": JOINTS, "upper": True})
    heading_hip_pos = RewTerm(
        func=wm_rewards.heading_hip_pos,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
        },
    )
    stand_still = RewTerm(
        func=wm_rewards.stand_still,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    'FL_hip_joint',
                    'FL_thigh_joint',
                    'FL_calf_joint',
                    'FR_hip_joint',
                    'FR_thigh_joint',
                    'FR_calf_joint',
                    'RL_hip_joint',
                    'RL_thigh_joint',
                    'RL_calf_joint',
                    'RR_hip_joint',
                    'RR_thigh_joint',
                    'RR_calf_joint',
                ],
                preserve_order=True,
            ),
        },
    )
    foot_right_below_thigh = RewTerm(
        func=wm_rewards.foot_right_below_thigh,
        weight=-0.3,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=[
                    'FL_foot_link',
                    'FR_foot_link',
                    'RL_foot_link',
                    'RR_foot_link',
                    'FL_thigh_link',
                    'FR_thigh_link',
                    'RL_thigh_link',
                    'RR_thigh_link',
                ],
                preserve_order=True,
            ),
        },
    )
    stumble = RewTerm(
        func=wm_rewards.stumble,
        weight=-0.8,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    'FL_foot_link',
                    'FR_foot_link',
                    'RL_foot_link',
                    'RR_foot_link',
                ],
                preserve_order=True,
            ),
        },
    )
    tiptoe_L2 = RewTerm(
        func=wm_rewards.tiptoe_L2,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    'FL_foot_link',
                    'FR_foot_link',
                    'RL_foot_link',
                    'RR_foot_link',
                ],
                preserve_order=True,
            ),
        },
    )
    wheel_brake = RewTerm(
        func=wm_rewards.wheel_brake,
        weight=-0.005,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    'FL_foot_joint',
                    'FR_foot_joint',
                    'RL_foot_joint',
                    'RR_foot_joint',
                ],
                preserve_order=True,
            ),
        },
    )
    gait_swing_height = None
    orientation = RewTerm(func=wm_rewards.flat_orientation_l2, weight=-2.0)


@configclass
class FlatTerminationsCfg(BasicTerminationsCfg):
    """Episode termination conditions on flat ground."""

    time_out = DoneTerm(func=d5w.gym_time_out, time_out=True)
    base_contact = DoneTerm(
        func=d5w.gym_base_contact,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
        },
    )
    below_terrain = DoneTerm(func=d5w.below_terrain)
    terrain_boundary = None


@configclass
class D5wFlatVelocityEnvCfg(BasicWmRobotEnvCfg):
    """Flat ground with the D5W SuperMimic flat reward weights."""

    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    terminations: FlatTerminationsCfg = FlatTerminationsCfg()
    commands: FlatCommandsCfg = FlatCommandsCfg()
    events: FlatEventsCfg = FlatEventsCfg()
    rewards: FlatRewardsCfg = FlatRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        configure_flat_scene(self)


def make_flat_env_cfg():
    return configure_wm(D5wFlatVelocityEnvCfg())


# -----------------------------------------------------------------------------
# Rough terrain
# -----------------------------------------------------------------------------


@configclass
class RoughCommandsCfg(CommandsCfg):
    """Velocity commands on generated terrain."""

    base_velocity = D5wVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        heading_command=True,
        rel_heading_envs=1.0,
        rel_standing_envs=0.2,
        heading_control_stiffness=0.5,
        ranges=D5wVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.6, 1.6),
            lin_vel_y=(-0.75, 0.75),
            ang_vel_z=(-1.5, 1.5),
            heading=(-3.14, 3.14),
        ),
    )


@configclass
class RoughEventsCfg(EventCfg):
    """Startup, reset and interval randomization on rough terrain."""

    physics_material = EventTerm(
        func=gym_randomize_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.25),
            "dynamic_friction_range": (0.4, 1.25),
            "restitution_range": (0.1, 1.0),
            "num_buckets": 64,
        },
    )
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )
    link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!base_link$).*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.03, 0.03)},
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
            "velocity_range": {axis: (-0.5, 0.5) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": JOINTS,
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=gym_push_by_setting_velocity,
        mode="interval",
        interval_range_s=(15.0, 15.0),
        is_global_time=True,
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )


@configclass
class RoughRewardsCfg(D5wRewardsCfg):
    """Reward terms for D5W SuperMimic on rough terrain."""

    lin_vel_z = RewTerm(func=wm_rewards.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy = RewTerm(func=wm_rewards.ang_vel_xy_l2, weight=-0.05)
    tracking_lin_vel = RewTerm(func=wm_rewards.tracking_lin_vel, weight=1.5)
    tracking_ang_vel = RewTerm(func=wm_rewards.tracking_ang_vel, weight=0.75)
    base_height = RewTerm(func=wm_rewards.base_height, weight=-1.0, params={"target_height": 0.482})
    roll = RewTerm(func=wm_rewards.roll, weight=-0.2)
    gait_contact_slip = RewTerm(func=wm_rewards.gait_contact_slip, weight=-0.2, params={"asset_cfg": FEET})
    gait_swing_force = RewTerm(func=wm_rewards.gait_swing_force, weight=-0.2, params={"sensor_cfg": CONTACTS})
    dof_leg_vel = RewTerm(func=wm_rewards.joint_vel_l2, weight=-1e-4, params={"asset_cfg": LEGS})
    dof_wheel_vel = RewTerm(func=wm_rewards.joint_vel_l2, weight=-1e-4, params={"asset_cfg": WHEELS})
    dof_leg_acc = RewTerm(func=wm_rewards.joint_acceleration, weight=-2.5e-7, params={"asset_cfg": LEGS})
    dof_wheel_acc = RewTerm(func=wm_rewards.joint_acceleration, weight=-2.5e-7, params={"asset_cfg": WHEELS})
    leg_torques = RewTerm(func=wm_rewards.commanded_torque, weight=-1e-5, params={"asset_cfg": LEGS})
    wheel_torques = RewTerm(func=wm_rewards.commanded_torque, weight=-5e-4, params={"asset_cfg": WHEELS})
    leg_power = RewTerm(func=wm_rewards.positive_power, weight=-2e-4, params={"asset_cfg": LEGS})
    wheel_power = RewTerm(func=wm_rewards.positive_power, weight=-1e-3, params={"asset_cfg": WHEELS})
    leg_action_rate = RewTerm(func=wm_rewards.action_change, weight=-0.04, params={"start": 0, "end": 12})
    wheel_action_rate = RewTerm(func=wm_rewards.action_change, weight=-0.2, params={"start": 12, "end": 16})
    collision = RewTerm(
        func=wm_rewards.gym_collision,
        weight=-1.0,
        params={
            "threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", ".*_thigh_link", ".*_calf_link"]),
        },
    )
    cbf_lower_limits = RewTerm(func=wm_rewards.cbf_limits, weight=-0.05, params={"asset_cfg": JOINTS})
    cbf_upper_limits = RewTerm(func=wm_rewards.cbf_limits, weight=-0.05, params={"asset_cfg": JOINTS, "upper": True})
    heading_hip_pos = RewTerm(
        func=wm_rewards.heading_hip_pos,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
        },
    )
    stand_still = RewTerm(
        func=wm_rewards.stand_still,
        weight=-1.0,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    'FL_hip_joint',
                    'FL_thigh_joint',
                    'FL_calf_joint',
                    'FR_hip_joint',
                    'FR_thigh_joint',
                    'FR_calf_joint',
                    'RL_hip_joint',
                    'RL_thigh_joint',
                    'RL_calf_joint',
                    'RR_hip_joint',
                    'RR_thigh_joint',
                    'RR_calf_joint',
                ],
                preserve_order=True,
            ),
        },
    )
    foot_right_below_thigh = RewTerm(
        func=wm_rewards.foot_right_below_thigh,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                body_names=[
                    'FL_foot_link',
                    'FR_foot_link',
                    'RL_foot_link',
                    'RR_foot_link',
                    'FL_thigh_link',
                    'FR_thigh_link',
                    'RL_thigh_link',
                    'RR_thigh_link',
                ],
                preserve_order=True,
            ),
        },
    )
    stumble = RewTerm(
        func=wm_rewards.stumble,
        weight=-0.8,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    'FL_foot_link',
                    'FR_foot_link',
                    'RL_foot_link',
                    'RR_foot_link',
                ],
                preserve_order=True,
            ),
        },
    )
    tiptoe_L2 = RewTerm(
        func=wm_rewards.tiptoe_L2,
        weight=-0.1,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=[
                    'FL_foot_link',
                    'FR_foot_link',
                    'RL_foot_link',
                    'RR_foot_link',
                ],
                preserve_order=True,
            ),
        },
    )
    wheel_brake = RewTerm(
        func=wm_rewards.wheel_brake,
        weight=-0.005,
        params={
            "asset_cfg": SceneEntityCfg(
                "robot",
                joint_names=[
                    'FL_foot_joint',
                    'FR_foot_joint',
                    'RL_foot_joint',
                    'RR_foot_joint',
                ],
                preserve_order=True,
            ),
        },
    )
    gait_swing_height = None


@configclass
class RoughTerminationsCfg(BasicTerminationsCfg):
    """Episode termination conditions on generated terrain."""

    time_out = DoneTerm(func=d5w.gym_time_out, time_out=True)
    base_contact = DoneTerm(
        func=d5w.gym_base_contact,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
        },
    )
    below_terrain = DoneTerm(func=d5w.below_terrain)
    terrain_boundary = DoneTerm(func=d5w.terrain_boundary, time_out=True)


@configclass
class D5wRoughVelocityEnvCfg(BasicWmRobotEnvCfg):
    """Generated rough terrain with the D5W SuperMimic rough reward weights."""

    scene: RobotSceneCfg = make_scene(BASIC_ROUGH_TERRAIN_CFG)
    terminations: RoughTerminationsCfg = RoughTerminationsCfg()
    actions: ActionsCfg = ActionsCfg()
    observations: ObservationsCfg = ObservationsCfg()
    commands: RoughCommandsCfg = RoughCommandsCfg()
    events: RoughEventsCfg = RoughEventsCfg()
    rewards: RoughRewardsCfg = RoughRewardsCfg()
    wm_terrain_query: str = "global_heightfield_v1"


def make_rough_env_cfg():
    return configure_wm(D5wRoughVelocityEnvCfg())
