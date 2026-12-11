"""Reset-time gain randomization bridge; excluded from captured Warp stages."""
import copy
import torch
import warp as wp
from isaaclab.envs.mdp.events import randomize_actuator_gains as StableGains
from isaaclab_experimental.managers import ManagerTermBase
from isaaclab_experimental.utils.warp import WarpCapturable
from basic_loco_lib.envs.basic.simulation.mdp.d5w_events import gym_randomize_material as StableGymMaterial


@wp.kernel
def _gym_push(mask: wp.array(dtype=wp.bool), rng: wp.array(dtype=wp.uint32),
              velocity: wp.array(dtype=wp.spatial_vectorf), x_lo: float, x_hi: float,
              y_lo: float, y_hi: float, out: wp.array(dtype=wp.spatial_vectorf)):
    i = wp.tid()
    if mask[i]:
        state = rng[i]
        value = velocity[i]
        out[i] = wp.spatial_vectorf(wp.randf(state, x_lo, x_hi), wp.randf(state, y_lo, y_hi),
                                    value[2], value[3], value[4], value[5])
        rng[i] = state


def gym_push_by_setting_velocity(env, env_mask, velocity_range):
    if set(velocity_range) != {"x", "y"}:
        raise ValueError("D5W Gym pushes require x/y velocity ranges")
    if not hasattr(env, "_d5w_push_velocity_wp"):
        env._d5w_push_velocity_wp = wp.zeros(env.num_envs, dtype=wp.spatial_vectorf, device=env.device)
    asset = env.scene["robot"]
    wp.launch(_gym_push, dim=env.num_envs,
              inputs=[env_mask, env.rng_state_wp, asset.data.root_vel_w.warp,
                      *velocity_range["x"], *velocity_range["y"], env._d5w_push_velocity_wp], device=env.device)
    asset.write_root_velocity_to_sim_mask(root_velocity=env._d5w_push_velocity_wp, env_mask=env_mask)


class gym_randomize_material(ManagerTermBase):
    _warp_capturable = False

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._stable = StableGymMaterial(cfg, env)

    @WarpCapturable(False, reason="Gym material buckets are assigned once at startup")
    def __call__(self, env, env_mask, static_friction_range, dynamic_friction_range,
                 restitution_range, num_buckets, asset_cfg):
        ids = torch.nonzero(wp.to_torch(env_mask), as_tuple=False).flatten()
        self._stable(env, ids, static_friction_range, dynamic_friction_range,
                     restitution_range, num_buckets, asset_cfg)


class randomize_actuator_gains(ManagerTermBase):
    _warp_capturable = False

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        stable_cfg = copy.copy(cfg)
        stable_cfg.params = dict(cfg.params)
        entity = copy.copy(cfg.params["asset_cfg"])
        stable_cfg.params["asset_cfg"] = entity
        if not isinstance(entity.joint_ids, slice):
            entity.joint_ids = torch.as_tensor(entity.joint_ids, dtype=torch.long, device=env.device)
        self._stable = StableGains(stable_cfg, env)

    @WarpCapturable(False, reason="Reset-time actuator gain updates use the stable actuator writer")
    def __call__(self, env, env_mask, asset_cfg,
                 stiffness_distribution_params=None, damping_distribution_params=None,
                 operation="scale", distribution="uniform"):
        env_ids = torch.nonzero(wp.to_torch(env_mask), as_tuple=False).flatten()
        self._stable(env, env_ids, asset_cfg=self._stable.asset_cfg,
            stiffness_distribution_params=stiffness_distribution_params,
            damping_distribution_params=damping_distribution_params,
            operation=operation, distribution=distribution)
