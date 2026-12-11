"""Fixed-size device-resident replay laid out as ``(time, environment)``.

Ported from Uni-SuperMimic ``rl/algos/supermimic/replay.py``; the buffer
semantics (window masking, boundary-padded histories) are unchanged.
"""

from __future__ import annotations

import torch


def _make_fields(
    num_joints: int,
    context_dim: int,
    action_dim: int,
) -> dict[str, tuple[int | tuple[()], torch.dtype]]:
    state_dim = 13 + 2 * num_joints
    return {
        "s": (state_dim, torch.float32),
        "s1": (state_dim, torch.float32),
        "a": (action_dim, torch.float32),
        "a_prev": (action_dim, torch.float32),
        "xi": (context_dim, torch.float32),
        "r": ((), torch.float32),
        "f": ((), torch.long),
        "ep_step": ((), torch.int32),
        "done": ((), torch.bool),
    }


class ReplayBuffer:
    def __init__(
        self,
        T: int,
        N: int,
        device: str | torch.device,
        num_joints: int = 29,
        context_dim: int = 33,
        *,
        action_dim: int | None = None,
    ):
        self.T = T
        self.N = N
        self.device = torch.device(device)
        self.fields = _make_fields(num_joints, context_dim, num_joints if action_dim is None else action_dim)
        self.data = {}
        for key, (shape, dtype) in self.fields.items():
            field_shape = (T, N) + ((shape,) if isinstance(shape, int) else shape)
            self.data[key] = torch.zeros(field_shape, dtype=dtype, device=self.device)
        self.ptr = 0
        self.size = 0
        # Optional uniform subset (e.g. exclude held-out environments) without
        # allocating a [time, env] weight grid. Weighted sampling is unchanged.
        self.uniform_env_ids: torch.Tensor | None = None

    def add(self, transition: dict[str, torch.Tensor]) -> None:
        for key in self.fields:
            self.data[key][self.ptr] = transition[key]
        self.ptr = (self.ptr + 1) % self.T
        self.size = min(self.size + 1, self.T)

    def _row(self, age: torch.Tensor) -> torch.Tensor:
        """Map age-ordered time indices (zero is oldest) to storage rows."""
        return (self.ptr - self.size + age) % self.T

    def _sample_cells(
        self,
        B: int,
        ages: int,
        weights: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw ``B`` (age, env) cells, optionally proportional to row weights."""
        if weights is None:
            age = torch.randint(0, ages, (B,), device=self.device)
            if self.uniform_env_ids is None:
                env = torch.randint(0, self.N, (B,), device=self.device)
            else:
                ids = self.uniform_env_ids
                env = ids[torch.randint(0, len(ids), (B,), device=self.device)]
            return age, env
        flat = weights[:ages].reshape(-1).to(self.device)
        if flat.numel() != ages * self.N or float(flat.sum()) <= 0.0:
            raise ValueError("replay weights must cover the sampled grid with positive mass")
        picks = torch.multinomial(flat, B, replacement=True)
        return picks // self.N, picks % self.N

    def sample_windows(
        self,
        B: int,
        k: int,
        weights: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        """Sample ``k``-step windows and mask transitions after episode ends."""
        if not 1 <= k <= self.size:
            raise ValueError(f"window length must be in [1, {self.size}], got {k}")
        start, env = self._sample_cells(B, self.size - k + 1, weights)
        ages = start.unsqueeze(-1) + torch.arange(k, device=self.device)
        rows = self._row(ages)
        envs = env.unsqueeze(-1).expand_as(rows)
        out = {key: self.data[key][rows, envs] for key in ("s", "s1", "a", "xi", "done")}
        for key in ('failure', 'model_valid', 'contact_forces'):
            if key in self.data:
                out[key] = self.data[key][rows, envs]
        done = out["done"].float()
        mask = torch.cumprod(
            torch.cat((torch.ones(B, 1, device=self.device), 1 - done[:, :-1]), -1),
            -1,
        )
        out["mask"] = mask
        if 'model_valid' in out:
            out['mask'] = mask * torch.cumprod(out['model_valid'].float(), -1)
        return out

    def sample_starts(
        self,
        B: int,
        hist: int,
        weights: torch.Tensor | None = None,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
        """Sample imagination starts and oldest-first, boundary-padded histories.

        ``weights`` is an optional ``[size, N]`` row-weight grid over start cells.
        """
        if self.size == 0:
            raise ValueError("cannot sample from an empty replay buffer")
        if hist < 1:
            raise ValueError(f"history length must be positive, got {hist}")
        age, env = self._sample_cells(B, self.size, weights)
        row = self._row(age)
        ep_step = self.data["ep_step"][row, env].long()
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        valid = (back.unsqueeze(0) <= ep_step.unsqueeze(-1)) & (back.unsqueeze(0) <= age.unsqueeze(-1))
        back = torch.minimum(back.unsqueeze(0), ep_step.unsqueeze(-1))
        back = torch.minimum(back, age.unsqueeze(-1))
        history_rows = self._row(age.unsqueeze(-1) - back)
        history_envs = env.unsqueeze(-1).expand_as(history_rows)
        start = {key: self.data[key][row, env] for key in ("s", "a_prev", "xi", "f")}
        history = {
            key: self.data[key][history_rows, history_envs] for key in ("s", "a_prev", "xi", "f")
        }
        if 'reset_gait' in self.data:
            history['reset_gait'] = self.data['reset_gait'][history_rows, history_envs]
        history["valid"] = valid
        history["complete"] = (ep_step <= age) | (age >= hist - 1)
        return start, history


class WindowArchive:
    """Lazily allocated ring, independent of the source replay's overwrite."""
    def __init__(self,capacity):
        self.capacity=capacity;self.size=0;self.ptr=0;self.data={}

    @torch.no_grad()
    def add(self,window):
        n=min(len(window['s']),self.capacity)
        if n==0: return
        if not self.data:
            self.data={k:torch.empty((self.capacity,*v.shape[1:]),device=v.device,dtype=v.dtype)
                       for k,v in window.items()}
        ids=(self.ptr+torch.arange(n,device=window['s'].device))%self.capacity
        for k,v in window.items(): self.data[k][ids]=v[:n].detach()
        self.ptr=(self.ptr+n)%self.capacity;self.size=min(self.size+n,self.capacity)

    def sample(self,n):
        if self.size==0: raise ValueError('Cannot sample an empty event archive')
        ids=torch.randint(self.size,(n,),device=self.data['s'].device)
        return {k:v[ids] for k,v in self.data.items()}


__all__ = ["ReplayBuffer", "WindowArchive"]
