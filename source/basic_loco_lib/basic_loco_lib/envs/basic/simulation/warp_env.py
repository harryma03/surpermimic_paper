"""Warp environment with the same D5W lifecycle as the standard frontend."""
from isaaclab_experimental.envs import ManagerBasedRLEnvWarp
from .standard import D5wEnvMixin


class D5wEnvWarp(D5wEnvMixin, ManagerBasedRLEnvWarp):
    pass


# This registered environment implements the Warp manager lifecycle.
from isaaclab_experimental.envs.frontend import WarpFrontend
if __name__ not in WarpFrontend.WARP_ROOT_PREFIXES:
    WarpFrontend.WARP_ROOT_PREFIXES += (__name__,)
