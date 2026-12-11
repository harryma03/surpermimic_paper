"""Gym reset history semantics, preserving the existing Lab input permutation."""
import torch
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper


TERM_DIMS = (3, 3, 3, 16, 16, 16, 4)


class D5wGymHistoryWrapper(RslRlVecEnvWrapper):
    """Keep six frames, with five clean reset frames and a noisy current one.

Lab's term-major, oldest-first layout remains the public policy interface.
It is a fixed permutation of Gym's newest-first frame-major input. Train,
play and exported models therefore keep the same deployment convention.
"""
    def __init__(self, env, clip_actions=None):
        self._history = None
        self._history_obs = None
        super().__init__(env, clip_actions)

    def _prepare(self, obs, dones=None):
        parts = obs["policy"].split([6 * d for d in TERM_DIMS], dim=-1)
        frame = torch.cat([p.reshape(self.num_envs, 6, d)[:, -1] for p, d in zip(parts, TERM_DIMS)], -1)
        clean = obs["critic"][:, :61].clone()
        command = self.unwrapped.command_manager.get_term("base_velocity")
        reset_gait = getattr(command, "gym_reset_gait", None)
        if reset_gait is not None:
            clean[:, -4:] = reset_gait if torch.is_tensor(reset_gait) else reset_gait.torch
        if self._history is None:
            self._history = clean[:, None, :].expand(-1, 6, -1).clone()
        else:
            self._history = torch.cat((self._history[:, 1:], frame[:, None]), dim=1)
            if dones is not None:
                self._history = torch.where(dones.bool()[:, None, None], clean[:, None], self._history)
        self._history[:, -1] = frame
        result = obs.clone(False)
        result["policy"] = torch.cat([p.flatten(1) for p in self._history.split(TERM_DIMS, dim=-1)], -1)
        result["critic"] = obs["critic"].clamp(-100.0, 100.0)
        self._history_obs = result
        return result

    def get_observations(self):
        if self._history_obs is None:
            return self._prepare(super().get_observations())
        return self._history_obs

    def step(self, actions):
        obs, rewards, dones, extras = super().step(actions)
        return self._prepare(obs, dones), rewards, dones, extras

    def reset(self, *, seed=None):
        if seed is None:
            obs, extras = super().reset()
        else:
            from tensordict import TensorDict

            observations, extras = self.env.reset(seed=seed)
            obs = TensorDict(observations, batch_size=[self.num_envs])
        self._history = self._history_obs = None
        return self._prepare(obs), extras
