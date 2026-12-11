"""D5W PPO and SuperMimic tasks."""


def register_tasks():
    """Register both D5W training families with Gym."""
    from .ppo import task_cfg as ppo
    from .surpermimic import task_cfg as surpermimic

    ppo.register_tasks()
    surpermimic.register_tasks()
