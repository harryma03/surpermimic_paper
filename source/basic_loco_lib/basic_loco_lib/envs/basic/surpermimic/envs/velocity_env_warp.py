"""D5W WM bridge on Newton physics and the Warp manager lifecycle."""
from isaaclab_experimental.envs.frontend import WarpFrontend
from basic_loco_lib.envs.basic.simulation.warp_env import D5wEnvWarp
from .velocity_env import VelocityWmBridge


class VelocityWmEnvWarp(VelocityWmBridge, D5wEnvWarp):
    pass


if __name__ not in WarpFrontend.WARP_ROOT_PREFIXES:
    WarpFrontend.WARP_ROOT_PREFIXES += (__name__,)
