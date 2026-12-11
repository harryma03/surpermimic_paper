"""D5W SuperMimic task matrix and Gym registration."""

from functools import partial

from basic_loco_lib.envs.backends import make_wm_env_cfg
from basic_loco_lib.tasks.registry import register_wm_task

from .env_cfg import make_flat_env_cfg, make_rough_env_cfg


def register_tasks(robot="D5W-EVT3", configure=None):
    for suffix, backend, env_class in (
        ("", None, "velocity_env:VelocityWmEnv"),
        ("-Newton", "newton", "velocity_env:VelocityWmEnv"),
        ("-PhysX", "physx", "velocity_env:VelocityWmEnv"),
        ("-Warp", "warp", "velocity_env_warp:VelocityWmEnvWarp"),
    ):
        for terrain, cfg in (("Flat", make_flat_env_cfg), ("Rough", make_rough_env_cfg)):
            if configure is not None:
                cfg = partial(_configured, cfg, configure)
            register_wm_task(
                f"{robot}-Velocity-{terrain}-WM{suffix}",
                env=f"basic_loco_lib.envs.basic.surpermimic.envs.{env_class}",
                env_cfg=make_wm_env_cfg(cfg, backend),
                play_env_cfg=make_wm_env_cfg(cfg, backend, play=True),
                agent_cfg=f"{__package__}.agent_cfg:velocity_wm_config",
                learner="basic_loco_lib.envs.basic.surpermimic.agents.learner:VelocityWmLearner",
                wrapper="basic_loco_lib.envs.basic.simulation.gym_history:D5wGymHistoryWrapper",
                lifecycle="basic_loco_lib.envs.basic.surpermimic.lifecycle:D5wWmTaskLifecycle",
            )


def _configured(factory, configure):
    return configure(factory())
