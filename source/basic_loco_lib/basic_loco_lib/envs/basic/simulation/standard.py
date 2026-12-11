"""D5W policy-step action delay, assembly offsets and positive total reward."""
import torch
from isaaclab.envs import ManagerBasedRLEnv
from basic_loco_lib.robots.d5w.config import LEG_NAMES, WHEEL_NAMES

from .mdp.d5w import tensor


class D5wEnvMixin:
    def _ensure_d5w_state(self):
        if hasattr(self, "d5w_raw_actions"):
            return
        n = self.num_envs
        self.d5w_raw_actions = torch.zeros(n, 16, device=self.device)
        self.d5w_previous_actions = torch.zeros_like(self.d5w_raw_actions)
        self.d5w_action_queue = torch.zeros(n, 3, 16, device=self.device)
        self.d5w_delay = torch.zeros(n, dtype=torch.long, device=self.device)
        self.d5w_assembly = torch.zeros(n, 12, device=self.device)
        self._d5w_delayed_actions = torch.zeros_like(self.d5w_raw_actions)
        self._d5w_gather_index = self.d5w_delay.view(n, 1, 1).expand(n, 1, 16)
        robot = self.scene["robot"]
        self.d5w_leg_ids, _ = robot.find_joints(LEG_NAMES, preserve_order=True)
        self.d5w_wheel_ids, _ = robot.find_joints(WHEEL_NAMES, preserve_order=True)
        scale = self.cfg.actions.leg_position.scale
        self._d5w_inverse_leg_scale = (
            torch.tensor([1.0 / scale[name] for name in LEG_NAMES], device=self.device)
            if isinstance(scale, dict) else 1.0 / scale
        )
        robot.d5w_assembly_error = torch.zeros_like(self._d5w_tensor(robot.data.joint_pos))
        self._wm_posture_foot_ids, _ = robot.find_bodies([f"{leg}_foot_link" for leg in ("FL", "FR", "RL", "RR")], preserve_order=True)
        self._wm_previous_foot_vz = torch.zeros(n, 4, device=self.device)

    @staticmethod
    def _d5w_tensor(value):
        return tensor(value)

    def _reset_idx(self, env_ids, *args, **kwargs):
        self._ensure_d5w_state()
        ids = slice(None) if env_ids is None else env_ids
        if isinstance(ids, (list, tuple, range)):
            ids = torch.as_tensor(ids, dtype=torch.long, device=self.device)
        elif not isinstance(ids, (slice, torch.Tensor)):
            ids = self._d5w_tensor(ids)
        # Warp may supply a boolean mask.
        count = self.d5w_raw_actions[ids].shape[0]
        self.d5w_raw_actions[ids] = 0
        self.d5w_previous_actions[ids] = 0
        self.d5w_action_queue[ids] = 0
        self.d5w_delay[ids] = torch.randint(0, 3, (count,), device=self.device)
        self.d5w_assembly[ids] = torch.empty(count, 12, device=self.device).uniform_(-0.05, 0.05)
        # Assign through a selected full row to avoid mixed indexing shape ambiguity.
        errors = self.scene["robot"].d5w_assembly_error[ids].clone()
        errors[:, self.d5w_leg_ids] = self.d5w_assembly[ids]
        self.scene["robot"].d5w_assembly_error[ids] = errors
        result = super()._reset_idx(env_ids, *args, **kwargs)
        # Curriculum must see the terminal heights; the next observation must
        # instead query the newly reset pose and terrain origin.
        self._d5w_height_revision = getattr(self, "_d5w_height_revision", 0) + 1
        return result

    def step(self, action):
        self._ensure_d5w_state()
        self._wm_previous_foot_vz.copy_(self._d5w_tensor(self.scene["robot"].data.body_link_lin_vel_w)[:, self._wm_posture_foot_ids, 2])
        self.d5w_previous_actions.copy_(self.d5w_raw_actions)
        torch.clamp(action, -10, 10, out=self.d5w_raw_actions)
        self.d5w_action_queue[:, 2].copy_(self.d5w_action_queue[:, 1])
        self.d5w_action_queue[:, 1].copy_(self.d5w_action_queue[:, 0])
        queued = self.d5w_action_queue[:, 0]
        queued.copy_(self.d5w_raw_actions)
        previous_weight = getattr(self.cfg, "action_filter_previous_weight", 0.0)
        if previous_weight:
            queued.mul_(1 - previous_weight).add_(self.d5w_previous_actions, alpha=previous_weight)
        torch.gather(self.d5w_action_queue, 1, self._d5w_gather_index,
                     out=self._d5w_delayed_actions.unsqueeze(1))
        delayed = self._d5w_delayed_actions
        # The old controller sees measured q + assembly_error.
        delayed[:, :12].sub_(self.d5w_assembly * self._d5w_inverse_leg_scale)
        result = super().step(delayed)
        if self.cfg.only_positive_rewards:
            result[1].clamp_(min=0.0)
        return result


class D5wEnv(D5wEnvMixin, ManagerBasedRLEnv):
    pass
