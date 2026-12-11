"""Robot-independent reward slots and defaults for velocity tasks."""

from isaaclab.managers import RewardTermCfg
from isaaclab.utils import configclass

from .. import mdp


@configclass
class BaseRewardsCfg:
    """Common penalties plus optional terms that a robot task can bind."""

    tracking_lin_vel: RewardTermCfg | None = None
    tracking_ang_vel: RewardTermCfg | None = None
    lin_vel_z: RewardTermCfg = RewardTermCfg(func=mdp.lin_vel_z_l2, weight=-2.0)
    ang_vel_xy: RewardTermCfg = RewardTermCfg(func=mdp.ang_vel_xy_l2, weight=-0.05)
