"""D5W PPO task matrix and Gym registration."""

from functools import partial

from basic_loco_lib.envs.backends import make_ppo_env_cfg
from basic_loco_lib.tasks.registry import register_ppo_task

from .env_cfg import D5wFlatVelocityEnvCfg, D5wRoughVelocityEnvCfg


def register_tasks(robot="D5W-EVT3", configure=None):
    environment = "basic_loco_lib.envs.basic.simulation"
    for backend, env_class in (
        (None, "standard:D5wEnv"),
        ("warp", "warp_env:D5wEnvWarp"),
    ):
        backend_suffix = "-Warp" if backend == "warp" else ""
        for terrain_suffix, cfg, runner in (
            ("", D5wRoughVelocityEnvCfg, "D5wPlainPPORunnerCfg"),
            ("-Flat", D5wFlatVelocityEnvCfg, "D5wFlatPPORunnerCfg"),
        ):
            if configure is not None:
                cfg = partial(_configured, cfg, configure)
            for algorithm_suffix in ("", "-PPO"):
                register_ppo_task(
                    f"{robot}-Velocity{terrain_suffix}{algorithm_suffix}{backend_suffix}",
                    env=f"{environment}.{env_class}",
                    env_cfg=make_ppo_env_cfg(cfg, backend),
                    play_env_cfg=make_ppo_env_cfg(cfg, backend, play=True),
                    agent_cfg=f"{__package__}.agent_cfg:{runner}",
                )


def _configured(factory, configure):
    return configure(factory())
