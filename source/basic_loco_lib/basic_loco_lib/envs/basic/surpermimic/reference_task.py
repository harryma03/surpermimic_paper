"""Register the Basic SuperMimic flat task."""

from basic_loco_lib.tasks.registry import register_wm_task

_BASIC = "basic_loco_lib.envs.basic"


def register_task():
    register_wm_task(
        "Basic-Velocity-Flat-WM-v0",
        env=f"{__package__}.envs.velocity_env:VelocityWmEnv",
        env_cfg=f"{__package__}.env_cfg:make_flat_env_cfg",
        play_env_cfg=f"{__package__}.env_cfg:make_flat_play_env_cfg",
        agent_cfg=f"{__package__}.agent_cfg:velocity_wm_config",
        learner=f"{__package__}.agents.learner:VelocityWmLearner",
        wrapper=f"{_BASIC}.simulation.gym_history:D5wGymHistoryWrapper",
        lifecycle=f"{__package__}.lifecycle:D5wWmTaskLifecycle",
    )
