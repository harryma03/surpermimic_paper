"""Ordinary RSL-RL PPO with Gym's joint actor/critic gradient clipping.

The upstream PPO objective, GAE, minibatches, optimizer and checkpoints are
unchanged. A pre-step hook clips the combined parameters after backward and
distributed reduction. This avoids copying PPO.update or patching site-packages.
"""
from itertools import chain

import torch
from rsl_rl.algorithms import PPO


class GymAlignedPPO(PPO):
    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        # Keep the saved, migrated RSL-RL config consistent with the effective
        # range below (the upstream distribution enforces its own 1e-6 floor).
        cfg["actor"]["distribution_cfg"]["std_range"] = [1e-8, float("inf")]
        return PPO.construct_algorithm(obs, env, cfg, device)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._joint_grad_limit = self.max_grad_norm
        self._joint_clip_hook = self.optimizer.register_step_pre_hook(self._clip_joint_gradients)
        # Gym uses scalar std clipped at 1e-8, without an upper bound.
        distribution = self._raw_actor.distribution
        if distribution.std_type != "scalar":
            raise ValueError("GymAlignedPPO requires scalar action std")
        distribution.std_range = [1e-8, float("inf")]

    def _clip_joint_gradients(self, optimizer, args, kwargs):
        torch.nn.utils.clip_grad_norm_(
            chain(self.actor.parameters(), self.critic.parameters()), self._joint_grad_limit
        )

    def update(self):
        # Upstream applies two separate clipping operations. Make those
        # non-binding; the optimizer hook applies the finite joint limit once.
        self._joint_grad_limit = self.max_grad_norm
        self.max_grad_norm = float("inf")
        try:
            return super().update()
        finally:
            self.max_grad_norm = self._joint_grad_limit
