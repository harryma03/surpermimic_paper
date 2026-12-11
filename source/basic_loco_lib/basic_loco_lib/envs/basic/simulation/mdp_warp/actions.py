"""Missing Warp joint-velocity action for wheel-driven robots."""
import warp as wp
from isaaclab_experimental.envs.mdp.actions.joint_actions import JointAction


class JointVelocityAction(JointAction):
    """Use the shared Warp scaling/reset path and write velocity targets."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.use_default_offset:
            defaults = self._asset.data.default_joint_vel.warp.numpy()
            ids = range(self._asset.num_joints) if isinstance(self._joint_ids, slice) else self._joint_ids
            self._offset = wp.array([float(defaults[0, j]) for j in ids], dtype=wp.float32, device=self.device)

    def apply_actions(self):
        self._asset.set_joint_velocity_target_index(target=self.processed_actions, joint_ids=self._joint_ids_wp)
