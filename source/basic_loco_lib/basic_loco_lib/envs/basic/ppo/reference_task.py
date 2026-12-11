"""Register the Basic ppo flat task."""

from basic_loco_lib.tasks.registry import register_ppo_task

_BASIC = "basic_loco_lib.envs.basic"


def register_task():
    register_ppo_task(
        "Basic-Velocity-Flat-PPO-v0",
        env=f"{_BASIC}.simulation.standard:D5wEnv",
        env_cfg=f"{__package__}.env_cfg:make_flat_env_cfg",
        play_env_cfg=f"{__package__}.env_cfg:make_flat_play_env_cfg",
        agent_cfg=f"{__package__}.agent_cfg:D5wFlatPPORunnerCfg",
    )
