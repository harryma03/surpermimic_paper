"""D5W EVT3 asset and backend-independent action ordering."""
from .motor import D5wDCMotorCfg
from isaaclab.assets import ArticulationCfg
from basic_loco_lib import ASSETS_DIR
import isaaclab.sim as sim_utils

LEG_NAMES = [f"{leg}_{joint}_joint" for leg in ("FL", "FR", "RL", "RR")
             for joint in ("hip", "thigh", "calf")]
WHEEL_NAMES = [f"{leg}_foot_joint" for leg in ("FL", "FR", "RL", "RR")]
JOINT_NAMES = LEG_NAMES + WHEEL_NAMES

D5W_EVT3_CFG = ArticulationCfg(
    spawn=sim_utils.UrdfFileCfg(
        fix_base=False, activate_contact_sensors=True, merge_fixed_joints=True,
        joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
            gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True, solver_position_iteration_count=4, solver_velocity_iteration_count=0),
        rigid_props=sim_utils.RigidBodyPropertiesCfg(linear_damping=0.0, angular_damping=0.0,
            max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
        asset_path=str(ASSETS_DIR / "d5w_evt3/urdf/d5w.urdf"),
        replace_cylinders_with_capsules=False,
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, 0.6),
        joint_pos={".*_hip_joint": 0.0, ".*_thigh_joint": 0.785,
                   ".*_calf_joint": -1.57, ".*_foot_joint": 0.0},
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "legs": D5wDCMotorCfg(
            joint_names_expr=LEG_NAMES, stiffness=60.0, damping=3.0,
            effort_limit=150.0, effort_limit_sim=150.0,
            velocity_limit=31.4, saturation_effort=212.0,
        ),
        "wheels": D5wDCMotorCfg(
            joint_names_expr=WHEEL_NAMES, stiffness=0.0, damping=0.5,
            effort_limit=18.0, effort_limit_sim=18.0,
            velocity_limit=51.3, saturation_effort=25.7,
        ),
    },
)
