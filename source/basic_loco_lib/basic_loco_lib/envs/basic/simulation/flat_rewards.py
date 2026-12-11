"""Reward defaults for the D5W-backed reference tasks."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from basic_loco_lib.envs import mdp
from basic_loco_lib.envs.basic.simulation.mdp import d5w
from basic_loco_lib.envs.basic.simulation.reward_cfg import D5wRewardsCfg, LEGS, WHEELS


@configclass
class BasicFlatRewardsCfg(D5wRewardsCfg):
    """Only the overrides from D5wEvt3FlatCfg.rewards.scales."""
    lin_vel_z = RewTerm(func=mdp.lin_vel_z_l2, weight=-1.0)
    orientation = RewTerm(func=mdp.flat_orientation_l2, weight=-2.0)
    base_height = RewTerm(func=d5w.base_height, weight=-5.0, params={"target_height": 0.482})
    leg_torques = RewTerm(func=d5w.commanded_torque, weight=-2e-5, params={"asset_cfg": LEGS})
    wheel_torques = RewTerm(func=d5w.commanded_torque, weight=-1e-3, params={"asset_cfg": WHEELS})
