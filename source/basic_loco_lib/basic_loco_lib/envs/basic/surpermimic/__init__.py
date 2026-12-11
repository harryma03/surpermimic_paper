"""Basic SuperMimic environment configuration."""

from isaaclab.utils import configclass

from ..configuration import BasicVelocityEnvCfg, BasicVelocityObservationsCfg


@configclass
class BasicSuperMimicEnvCfg(BasicVelocityEnvCfg):
    """Environment defaults for world-model velocity-tracking tasks."""

    observations: BasicVelocityObservationsCfg = BasicVelocityObservationsCfg()
