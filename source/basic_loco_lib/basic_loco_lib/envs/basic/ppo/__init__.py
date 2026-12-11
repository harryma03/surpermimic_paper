"""Basic ppo environment configuration."""

from isaaclab.utils import configclass

from ..configuration import BasicVelocityEnvCfg, BasicVelocityObservationsCfg


@configclass
class BasicPpoEnvCfg(BasicVelocityEnvCfg):
    """Environment defaults for PPO velocity-tracking tasks."""

    observations: BasicVelocityObservationsCfg = BasicVelocityObservationsCfg()
