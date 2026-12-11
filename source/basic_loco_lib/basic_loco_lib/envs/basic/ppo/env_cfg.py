"""D5W-backed ppo reference environment configurations."""

from isaaclab.utils import configclass

from basic_loco_lib.envs.backends import make_ppo_env_cfg

from . import BasicPpoEnvCfg
from basic_loco_lib.envs.basic.simulation.env_template import (
    D5wVelocityEnvTemplate,
    configure_flat_env,
)
from basic_loco_lib.envs.basic.simulation.observations import D5wHistoryObservationsCfg
from basic_loco_lib.envs.basic.simulation.reward_cfg import D5wRewardsCfg

from ..simulation.flat_rewards import BasicFlatRewardsCfg


@configclass
class BasicPpoRobotEnvCfg(D5wVelocityEnvTemplate, BasicPpoEnvCfg):
    rewards: D5wRewardsCfg = D5wRewardsCfg()


@configclass
class BasicPpoFlatEnvCfg(BasicPpoRobotEnvCfg):
    observations: D5wHistoryObservationsCfg = D5wHistoryObservationsCfg()
    rewards: BasicFlatRewardsCfg = BasicFlatRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.configure_terrain()

    def configure_terrain(self):
        configure_flat_env(self)


def make_flat_env_cfg():
    cfg = BasicPpoFlatEnvCfg()
    cfg.select_physics_backend("newton")
    return cfg


make_flat_play_env_cfg = make_ppo_env_cfg(make_flat_env_cfg, play=True)
