"""Gym material and global push events for the D5W PPO tasks."""
import torch
import warp as wp
from isaaclab.managers import ManagerTermBase


def gym_push_by_setting_velocity(env, env_ids, velocity_range):
    """Gym replaces world vx/vy at a global interval, preserving other axes."""
    if set(velocity_range) != {"x", "y"}:
        raise ValueError("D5W Gym pushes require x/y velocity ranges")
    asset = env.scene["robot"]
    rows = slice(None) if env_ids is None else env_ids
    value = asset.data.root_vel_w
    value = value if torch.is_tensor(value) else value.torch
    velocity = value[rows].clone()
    velocity[:, 0].uniform_(*velocity_range["x"])
    velocity[:, 1].uniform_(*velocity_range["y"])
    asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)


def material_samples(num_envs, num_buckets, friction_range, restitution_range):
    """One friction value and one independent restitution value per robot."""
    friction_ids = torch.randint(num_buckets, (num_envs, 1), device="cpu")
    friction_buckets = torch.empty(num_buckets, 1).uniform_(*friction_range)
    restitution_ids = torch.randint(num_buckets, (num_envs, 1), device="cpu")
    restitution_buckets = torch.empty(num_buckets, 1).uniform_(*restitution_range)
    return friction_buckets[friction_ids].reshape(num_envs, 1), restitution_buckets[restitution_ids].reshape(num_envs, 1)


class gym_randomize_material(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.asset = env.scene[cfg.params["asset_cfg"].name]
        self.friction, self.restitution = material_samples(
            env.num_envs, cfg.params["num_buckets"], cfg.params["static_friction_range"],
            cfg.params["restitution_range"])

    def __call__(self, env, env_ids, static_friction_range, dynamic_friction_range,
                 restitution_range, num_buckets, asset_cfg):
        if tuple(static_friction_range) != tuple(dynamic_friction_range):
            raise ValueError("Gym uses one friction coefficient for both static and dynamic friction")
        ids = torch.arange(env.num_envs, dtype=torch.int32) if env_ids is None else torch.as_tensor(env_ids, device="cpu", dtype=torch.int32)
        view = self.asset.root_view
        if self.asset.__backend_name__ == "physx":
            materials = wp.to_torch(view.get_material_properties())
            materials[ids, :, 0] = self.friction[ids]
            materials[ids, :, 1] = self.friction[ids]
            materials[ids, :, 2] = self.restitution[ids]
            view.set_material_properties(wp.from_torch(materials), wp.from_torch(ids))
        elif self.asset.__backend_name__ == "newton":
            from newton import ModelFlags
            manager = env.sim.physics_manager
            model = manager.get_model()
            friction = wp.to_torch(view.get_attribute("shape_material_mu", model)[:, 0])
            restitution = wp.to_torch(view.get_attribute("shape_material_restitution", model)[:, 0])
            rows = ids.to(device=env.device, dtype=torch.long)
            friction[rows] = self.friction[ids].to(env.device)
            restitution[rows] = self.restitution[ids].to(env.device)
            manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
        else:
            raise ValueError(f"Unsupported D5W material backend: {self.asset.__backend_name__}")
