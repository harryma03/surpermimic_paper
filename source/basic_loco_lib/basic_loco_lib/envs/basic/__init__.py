"""Robot-independent velocity environment defaults."""

from importlib import import_module

__all__ = [
    "BaseRewardsCfg",
    "BasicVelocityEnvCfg",
    "BasicVelocityPolicyObsCfg",
    "BasicVelocityCriticObsCfg",
    "BasicVelocityObservationsCfg",
    "BasicPpoEnvCfg",
    "BasicSuperMimicEnvCfg",
    "DEFAULT_POLICY_HISTORY_LENGTH",
    "reorder_observation_terms",
]


def __getattr__(name):
    if name == "BaseRewardsCfg":
        return getattr(import_module(".rewards", __name__), name)
    if name == "BasicPpoEnvCfg":
        return getattr(import_module(".ppo", __name__), name)
    if name == "BasicSuperMimicEnvCfg":
        return getattr(import_module(".surpermimic", __name__), name)
    if name in __all__:
        return getattr(import_module(".configuration", __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
