"""Backend selection for the built-in velocity environment runtime."""

from collections.abc import Callable
from typing import Literal

from .basic import BasicPpoEnvCfg, BasicSuperMimicEnvCfg
from .basic.simulation.env_template import PLAY_NUM_ENVS

Backend = Literal["physx", "newton", "warp"]


def _select_standard_backend(cfg, backend: Backend | None):
    if backend is None:
        return
    if backend in ("physx", "newton"):
        cfg.select_physics_backend(backend)
    else:
        raise ValueError(f"Unknown velocity backend: {backend!r}")


def make_ppo_env_cfg(
    config: Callable[[], BasicPpoEnvCfg],
    backend: Backend | None = None,
    *,
    play: bool = False,
):
    """Return a Gym config factory for the selected PPO backend."""
    def build():
        cfg = config()
        if backend == "warp":
            from .basic.simulation.warp import adapt_d5w

            adapt_d5w(cfg)
        else:
            _select_standard_backend(cfg, backend)
        if play:
            cfg.scene.num_envs = PLAY_NUM_ENVS
        return cfg

    return build


def make_wm_env_cfg(
    config: Callable[[], BasicSuperMimicEnvCfg],
    backend: Backend | None = None,
    *,
    play: bool = False,
):
    """Return a Gym config factory for the selected SuperMimic backend."""
    def build():
        cfg = config()
        if play:
            cfg.scene.num_envs = PLAY_NUM_ENVS
        if backend == "warp":
            from .basic.simulation.warp import adapt_d5w

            adapt_d5w(cfg, preserve_reward_callbacks=True)
        else:
            _select_standard_backend(cfg, backend)
        return cfg

    return build
