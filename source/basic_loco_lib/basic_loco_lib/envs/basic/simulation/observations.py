"""D5W joint bindings and gait observations on top of velocity defaults."""

from isaaclab.managers import ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from basic_loco_lib.envs import mdp
from basic_loco_lib.envs.basic import (
    DEFAULT_POLICY_HISTORY_LENGTH,
    BasicVelocityCriticObsCfg,
    BasicVelocityPolicyObsCfg,
)
from basic_loco_lib.robots.d5w.config import JOINT_NAMES

from .mdp import d5w

JOINTS = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)


@configclass
class D5wPolicyObsCfg(BasicVelocityPolicyObsCfg):
    """D5W policy observations with the inherited velocity feature order."""

    history_length = 0
    projected_gravity: ObservationTermCfg = ObservationTermCfg(
        func=d5w.gravity,
        params={"noisy": True},
        clip=(-100.0, 100.0),
    )
    joint_pos_rel: ObservationTermCfg = ObservationTermCfg(
        func=d5w.joint_position,
        params={"asset_cfg": JOINTS, "noisy": True},
        clip=(-100.0, 100.0),
    )
    joint_vel_rel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.joint_vel,
        params={"asset_cfg": JOINTS},
        scale=0.05,
        clip=(-2000.0, 2000.0),
        noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5),
    )
    last_action: ObservationTermCfg = ObservationTermCfg(func=d5w.last_action, clip=(-100.0, 100.0))
    gait_phase: ObservationTermCfg = ObservationTermCfg(func=d5w.gait_observation)

    def __post_init__(self):
        self.gait_phase.clip = self.last_action.clip


@configclass
class D5wCriticObsCfg(BasicVelocityCriticObsCfg):
    """D5W critic observations with privileged terrain heights."""

    projected_gravity: ObservationTermCfg = ObservationTermCfg(func=d5w.gravity)
    joint_pos_rel: ObservationTermCfg = ObservationTermCfg(
        func=d5w.joint_position,
        params={"asset_cfg": JOINTS},
    )
    joint_vel_rel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.joint_vel,
        params={"asset_cfg": JOINTS},
        scale=0.05,
    )
    last_action: ObservationTermCfg = ObservationTermCfg(func=d5w.last_action)
    gait_phase: ObservationTermCfg = ObservationTermCfg(func=d5w.gait_observation)
    height_measurements: ObservationTermCfg = ObservationTermCfg(func=d5w.height_observation)


@configclass
class D5wObservationsCfg:
    policy: D5wPolicyObsCfg = D5wPolicyObsCfg()
    critic: D5wCriticObsCfg = D5wCriticObsCfg()


@configclass
class D5wHistoryObservationsCfg(D5wObservationsCfg):
    def __post_init__(self):
        self.policy.history_length = DEFAULT_POLICY_HISTORY_LENGTH
