"""Reusable scene initialization for the D5W simulation environments."""

import isaaclab.sim as sim_utils

from basic_loco_lib.robots.d5w.collision import (
    GYM_CONTACT_OFFSET,
    GYM_REST_OFFSET,
    spawn_d5w_with_gym_collisions,
)

from .terrain.gym_terrain import D5wGymTerrainGenerator


def configure_scene(cfg):
    """Apply the D5W spawn and sensor setup to an assembled task configuration."""
    if hasattr(cfg.sim, "use_newton_actuators"):
        cfg.sim.use_newton_actuators = False  # same explicit motor on both backends
    cfg.scene.robot.spawn = cfg.scene.robot.spawn.replace(
        func=spawn_d5w_with_gym_collisions,
        collision_props=sim_utils.CollisionPropertiesCfg(
            contact_offset=GYM_CONTACT_OFFSET, rest_offset=GYM_REST_OFFSET))
    cfg.sim.physics_material = cfg.scene.terrain.physics_material
    if cfg.scene.terrain.terrain_generator is not None:
        cfg.scene.terrain.terrain_generator = cfg.scene.terrain.terrain_generator.copy()
        cfg.scene.terrain.terrain_generator.class_type = D5wGymTerrainGenerator
    cfg.commands.base_velocity.gym_compatibility = True
    cfg.scene.contact_forces.update_period = cfg.sim.dt * cfg.decimation
    if cfg.scene.height_scanner is not None:
        cfg.scene.height_scanner.update_period = cfg.sim.dt * cfg.decimation
