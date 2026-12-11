"""Titatit articulation and explicit low-level PD controller."""

import torch
from isaaclab.actuators import IdealPDActuator, IdealPDActuatorCfg
from isaaclab.utils import configclass

from basic_loco_lib import ASSETS_DIR

from .d5w.config import D5W_EVT3_CFG, LEG_NAMES, WHEEL_NAMES
from .d5w.motor import D5wDCMotorCfg

TITATIT_URDF = ASSETS_DIR / "titatit/urdf/titatit_wm.urdf"
LEG_EFFORT_LIMIT = 55.0
WHEEL_EFFORT_LIMIT = 10.0
WHEEL_JOINT_SPEED_LIMIT = 25.0

# Experimental envelope. Use the existing joint speed cap as a no-load
# speed proxy and D5W's stall/rated ratio until Titatit is characterized.
WHEEL_DC_NO_LOAD_SPEED = WHEEL_JOINT_SPEED_LIMIT
WHEEL_DC_STALL_EFFORT = WHEEL_EFFORT_LIMIT * (25.7 / 18.0)
WHEEL_DC_ACTION_SCALE = 5.0
# DDTRobot/quadruped-wheel-titatit-rl, wheeled_titatit_constraint_him.py.
OFFICIAL_LEG_KP = 25.0
OFFICIAL_LEG_KD = 0.625


class TitatitPDActuator(IdealPDActuator):
    def compute(self, control_action, joint_pos, joint_vel):
        if self.cfg.wheel_command:
            # The upstream wheel controller treats the command as a relative
            # angle at each low-level tick: torque = Kp * command - Kd * qdot.
            wheel_effort = self.stiffness * control_action.joint_velocities
            control_action.joint_positions = joint_pos
            control_action.joint_velocities = torch.zeros_like(joint_vel)
            control_action.joint_efforts = control_action.joint_efforts + wheel_effort
        action = super().compute(control_action, joint_pos, joint_vel)
        self.computed_effort = self.applied_effort
        return action


@configclass
class TitatitPDActuatorCfg(IdealPDActuatorCfg):
    class_type: type = TitatitPDActuator
    wheel_command: bool = False


TITATIT_CFG = D5W_EVT3_CFG.replace(
    spawn=D5W_EVT3_CFG.spawn.replace(asset_path=str(TITATIT_URDF)),
    init_state=D5W_EVT3_CFG.init_state.replace(
        # Leave clearance for the reset joint-position randomization.
        pos=(0.0, 0.0, 0.5),
        joint_pos={
            "[FR]L_hip_joint": -0.04, "[FR]R_hip_joint": 0.04,
            "F[LR]_thigh_joint": 0.7029, "R[LR]_thigh_joint": -0.7029,
            "F[LR]_calf_joint": -1.4057, "R[LR]_calf_joint": 1.4057,
            ".*_foot_joint": 0.0,
        },
    ),
    actuators={
        "legs": TitatitPDActuatorCfg(
            joint_names_expr=LEG_NAMES, stiffness=60.0, damping=1.5,
            effort_limit=LEG_EFFORT_LIMIT, effort_limit_sim=LEG_EFFORT_LIMIT,
            velocity_limit_sim={".*_hip_joint": 52.4, ".*_(thigh|calf)_joint": 28.6},
        ),
        "wheels": TitatitPDActuatorCfg(
            joint_names_expr=WHEEL_NAMES, stiffness=10.0, damping=0.5,
            effort_limit=WHEEL_EFFORT_LIMIT, effort_limit_sim=WHEEL_EFFORT_LIMIT,
            velocity_limit_sim=WHEEL_JOINT_SPEED_LIMIT, wheel_command=True,
        ),
    },
)



TITATIT_WHEEL_DC_CFG = D5wDCMotorCfg(
    joint_names_expr=WHEEL_NAMES,
    stiffness=0.0,
    damping=0.5,
    effort_limit=WHEEL_EFFORT_LIMIT,
    effort_limit_sim=WHEEL_EFFORT_LIMIT,
    velocity_limit=WHEEL_DC_NO_LOAD_SPEED,
    velocity_limit_sim=WHEEL_JOINT_SPEED_LIMIT,
    saturation_effort=WHEEL_DC_STALL_EFFORT,
)
