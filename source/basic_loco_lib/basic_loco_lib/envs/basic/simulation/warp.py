"""Adapt D5W environment settings to the Warp frontend."""

from isaaclab_experimental.envs.frontend import WarpFrontend
from isaaclab_tasks_experimental.core.velocity.mdp.curriculums import terrain_levels_vel
from basic_loco_lib.envs.basic.simulation import mdp_warp
from basic_loco_lib.envs.basic.simulation.mdp_warp import d5w, d5w_events
from basic_loco_lib.envs.basic.simulation.mdp_warp.actions import JointVelocityAction
from basic_loco_lib.envs.basic.simulation.mdp_warp.obs_history import make_history_obs

from . import rewards


def adapt_d5w(cfg, *, preserve_reward_callbacks: bool = False):
    # Captured manager stages do not re-run Python lazy sensor getters.
    # Refresh ray/contact data in Scene.update before graph replay, including
    # after terrain-curriculum teleports, so stale rays cannot trigger reset loops.
    cfg.scene.lazy_sensor_update = False
    cfg.select_physics_backend("newton")
    cfg.actions.wheel_velocity.class_type = JointVelocityAction
    for group in (cfg.actions, cfg.events, cfg.rewards, cfg.terminations):
        for term in vars(group).values():
            if not hasattr(term, "func"):
                continue
            name = term.func.__name__
            if term.func.__module__ == rewards.__name__:
                if preserve_reward_callbacks and group is cfg.rewards:
                    term.params.pop("out", None)
                term.func = rewards.warp_callback(term.func)
            elif preserve_reward_callbacks and group is cfg.rewards:
                # Let the frontend resolve a custom reward's Warp implementation.
                continue
            elif name in ("randomize_actuator_gains", "gym_randomize_material", "gym_push_by_setting_velocity"):
                term.func = getattr(d5w_events, name)
            elif term.func.__module__.endswith(".mdp.d5w"):
                term.func = getattr(d5w, name)
            else:
                term.func = getattr(mdp_warp, name)
    if cfg.curriculum.terrain_levels is not None:
        cfg.curriculum.terrain_levels.func = terrain_levels_vel
    dims = {"velocity_commands": 3, "projected_gravity": 3, "base_ang_vel": 3,
            "base_lin_vel": 3, "joint_pos_rel": 16, "joint_vel_rel": 16,
            "last_action": 16, "gait_phase": 4,
            "height_measurements": 187 if cfg.scene.terrain.terrain_type == "generator" else 1}
    for group in (cfg.observations.policy, cfg.observations.critic):
        if group is None:
            continue
        history = max(1, group.history_length or 0)
        for name, term in vars(group).items():
            if not hasattr(term, "func"):
                continue
            source = getattr(d5w if term.func.__module__.endswith(".mdp.d5w") else mdp_warp, term.func.__name__)
            term.func = make_history_obs(source, history, frame_dim=dims[name], noise=term.noise)
            if isinstance(term.scale, (tuple, list)):
                term.scale = tuple(term.scale) * history
            term.noise = None
            term.history_length = 0
        group.history_length = 0
    WarpFrontend.adapt_cfg(cfg)
