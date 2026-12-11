"""Shared world-model training components."""

from .contracts import (
    MIMIC_WM_STATE_KEY,
    MIMIC_WM_TRANSITION_KEY,
    State,
    MimicWmMdpProtocol,
    SupportsMimicWmProtocol,
    SupportsMimicWmSamplerProtocol,
    get_mimic_wm_mdp,
)
from .geometry import flatten_state, invariant_features, unflatten_state
from .learner import MimicWmConfig, MimicWmLearner
from .networks import Critic, Policy, RunningNorm, WorldModel
from .replay import ReplayBuffer

__all__ = [
    "MIMIC_WM_STATE_KEY",
    "MIMIC_WM_TRANSITION_KEY",
    "State",
    "MimicWmConfig",
    "MimicWmLearner",
    "MimicWmMdpProtocol",
    "SupportsMimicWmProtocol",
    "SupportsMimicWmSamplerProtocol",
    "ReplayBuffer",
    "RunningNorm",
    "Critic",
    "Policy",
    "WorldModel",
    "flatten_state",
    "get_mimic_wm_mdp",
    "invariant_features",
    "unflatten_state",
]
