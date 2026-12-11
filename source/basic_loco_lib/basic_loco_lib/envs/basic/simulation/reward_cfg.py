"""D5W reward defaults for velocity tasks."""

from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from isaaclab.utils import configclass

from basic_loco_lib.envs import mdp
from basic_loco_lib.envs.basic.rewards import BaseRewardsCfg
from basic_loco_lib.robots.d5w.config import JOINT_NAMES, LEG_NAMES, WHEEL_NAMES

from . import rewards as posture_rewards
from .mdp import d5w


LEGS = SceneEntityCfg("robot", joint_names=LEG_NAMES, preserve_order=True)
WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_NAMES, preserve_order=True)
JOINTS = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)
FEET = SceneEntityCfg("robot", body_names=[f"{leg}_foot_link" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)
CONTACTS = SceneEntityCfg("contact_forces", body_names=[f"{leg}_foot_link" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)


@configclass
class D5wRewardsCfg(BaseRewardsCfg):
    """Default D5W simulator rewards, inherited by task-specific configs."""
    tracking_lin_vel = RewTerm(func=d5w.tracking_lin_vel, weight=1.5)
    tracking_ang_vel = RewTerm(func=d5w.tracking_ang_vel, weight=0.75)
    base_height = RewTerm(func=d5w.base_height, weight=-1.0, params={"target_height": 0.482})
    roll = RewTerm(func=d5w.roll, weight=-0.2)
    gait_contact_slip = RewTerm(func=d5w.gait_contact_slip, weight=-0.2, params={"asset_cfg": FEET})
    gait_swing_force = RewTerm(func=d5w.gait_swing_force, weight=-0.2, params={"sensor_cfg": CONTACTS})
    dof_leg_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": LEGS})
    dof_wheel_vel = RewTerm(func=mdp.joint_vel_l2, weight=-1e-4, params={"asset_cfg": WHEELS})
    dof_leg_acc = RewTerm(func=d5w.joint_acceleration, weight=-2.5e-7, params={"asset_cfg": LEGS})
    dof_wheel_acc = RewTerm(func=d5w.joint_acceleration, weight=-2.5e-7, params={"asset_cfg": WHEELS})
    leg_torques = RewTerm(func=d5w.commanded_torque, weight=-1e-5, params={"asset_cfg": LEGS})
    wheel_torques = RewTerm(func=d5w.commanded_torque, weight=-5e-4, params={"asset_cfg": WHEELS})
    leg_power = RewTerm(func=d5w.positive_power, weight=-2e-4, params={"asset_cfg": LEGS})
    wheel_power = RewTerm(func=d5w.positive_power, weight=-1e-3, params={"asset_cfg": WHEELS})
    leg_action_rate = RewTerm(func=d5w.action_change, weight=-0.04, params={"start": 0, "end": 12})
    wheel_action_rate = RewTerm(func=d5w.action_change, weight=-0.2, params={"start": 12, "end": 16})
    collision = RewTerm(
        func=d5w.gym_collision,
        weight=-1.0,
        params={
            "threshold": 0.1,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["base_link", ".*_thigh_link", ".*_calf_link"]),
        },
    )
    cbf_lower_limits = RewTerm(func=d5w.cbf_limits, weight=-0.05, params={"asset_cfg": JOINTS})
    cbf_upper_limits = RewTerm(func=d5w.cbf_limits, weight=-0.05, params={"asset_cfg": JOINTS, "upper": True})
    heading_hip_pos = RewTerm(
        func=d5w.heading_hip_pos,
        weight=-0.2,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=".*_hip_joint"),
        },
    )
    stand_still = RewTerm(
        func=posture_rewards.stand_still,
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
        func=posture_rewards.foot_right_below_thigh,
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
        func=posture_rewards.stumble,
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
        func=posture_rewards.tiptoe_L2,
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
        func=posture_rewards.wheel_brake,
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
