"""Ordinary D5W PPO with shared flat/rough exploration settings."""
from isaaclab.utils import configclass
from basic_loco_lib.algo.ppo.agent_cfg import BasicVelocityPpoCfg


@configclass
class D5wPlainPPORunnerCfg(BasicVelocityPpoCfg):
    """Ordinary PPO with Gym task observations and update conventions."""
    run_name = "gym_ppo512_v2"
    d5w_config_version = "gym_ppo_v2"

    def __post_init__(self):
        self.obs_groups = {"actor": ["policy"], "critic": ["critic"]}
        self.d5w_gym_history = True


@configclass
class D5wFlatPPORunnerCfg(D5wPlainPPORunnerCfg):
    """Flat entry point inheriting Gym's initial std=0.5 and entropy=0.01."""
