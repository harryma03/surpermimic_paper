"""D5W PPO learner settings derived from the Basic flat configuration."""

from isaaclab.utils import configclass

from basic_loco_lib.envs.basic.ppo.agent_cfg import D5wFlatPPORunnerCfg as D5wFlatPPORunnerCfg


@configclass
class D5wPlainPPORunnerCfg(D5wFlatPPORunnerCfg):
    """Override rough-terrain PPO learner settings here."""
