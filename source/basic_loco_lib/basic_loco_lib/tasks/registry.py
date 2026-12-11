"""Public Gym registration helpers for external locomotion tasks."""

from collections.abc import Callable
from typing import Any

import gymnasium as gym

EntryPoint = str | Callable[..., Any]


def register_ppo_task(
    task_id: str,
    *,
    env: EntryPoint,
    env_cfg: EntryPoint,
    agent_cfg: EntryPoint,
    play_env_cfg: EntryPoint | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> None:
    """Register a task for the RSL-RL PPO launcher."""
    kwargs = dict(env_kwargs or {})
    kwargs.update(env_cfg_entry_point=env_cfg, rsl_rl_cfg_entry_point=agent_cfg)
    if play_env_cfg is not None:
        kwargs["play_env_cfg_entry_point"] = play_env_cfg
    gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs=kwargs)


def register_wm_task(
    task_id: str,
    *,
    env: EntryPoint,
    env_cfg: EntryPoint,
    agent_cfg: EntryPoint,
    learner: EntryPoint,
    play_env_cfg: EntryPoint | None = None,
    wrapper: EntryPoint | None = None,
    lifecycle: EntryPoint | None = None,
    env_kwargs: dict[str, Any] | None = None,
) -> None:
    """Register a world-model task and its optional runner integrations."""
    kwargs = dict(env_kwargs or {})
    kwargs.update(
        env_cfg_entry_point=env_cfg,
        wm_cfg_entry_point=agent_cfg,
        wm_learner_entry_point=learner,
    )
    for key, value in (
        ("play_env_cfg_entry_point", play_env_cfg),
        ("wm_wrapper_entry_point", wrapper),
        ("wm_lifecycle_entry_point", lifecycle),
    ):
        if value is not None:
            kwargs[key] = value
    gym.register(id=task_id, entry_point=env, disable_env_checker=True, kwargs=kwargs)
