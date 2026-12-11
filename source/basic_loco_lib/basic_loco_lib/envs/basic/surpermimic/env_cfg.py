"""D5W-backed surpermimic reference environment configurations."""

from isaaclab.utils import configclass

from basic_loco_lib.envs.backends import make_wm_env_cfg

from . import BasicSuperMimicEnvCfg
from basic_loco_lib.envs.basic.simulation import rewards as wm_rewards
from basic_loco_lib.envs.basic.simulation.env_template import (
    D5wVelocityEnvTemplate,
    configure_flat_env,
)
from basic_loco_lib.envs.basic.simulation.observations import D5wHistoryObservationsCfg
from basic_loco_lib.envs.basic.simulation.reward_cfg import D5wRewardsCfg

from ..simulation.flat_rewards import BasicFlatRewardsCfg


@configclass
class BasicWmRobotEnvCfg(D5wVelocityEnvTemplate, BasicSuperMimicEnvCfg):
    rewards: D5wRewardsCfg = D5wRewardsCfg()
    wm_base_clearance: str = "center"


@configclass
class BasicWmFlatEnvCfg(BasicWmRobotEnvCfg):
    observations: D5wHistoryObservationsCfg = D5wHistoryObservationsCfg()
    rewards: BasicFlatRewardsCfg = BasicFlatRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.configure_terrain()

    def configure_terrain(self):
        configure_flat_env(self)


def configure_wm(cfg):
    """Apply world-model defaults to an environment with task-declared rewards."""
    cfg.wm_ppo_aligned = True
    cfg.wm_contact_softness = 0.01
    cfg.wm_reward_diagnostics_interval = 10
    return cfg


def make_flat_env_cfg():
    cfg = configure_wm(BasicWmFlatEnvCfg())
    # The Basic reference still inherits the standard reward terms.
    for term in vars(cfg.rewards).values():
        if hasattr(term, "func"):
            term.func = getattr(wm_rewards, term.func.__name__)
    cfg.select_physics_backend("newton")
    return cfg


make_flat_play_env_cfg = make_wm_env_cfg(make_flat_env_cfg, play=True)
