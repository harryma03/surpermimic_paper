"""Share D5W Flat/Rough optimizer, horizon and network defaults."""
from dataclasses import dataclass, field

from basic_loco_lib.algo.surpermimic.velocity_cfg import BasicVelocityWmCfg


@dataclass
class VelocityWmConfig(BasicVelocityWmCfg):
    """D5W training defaults and checkpoint-compatible options."""

    task_id: str = "D5W-EVT3-Velocity-Flat-WM"
    history_reset_mode: str = 'gym_clean'
    comparison_version: str = 'ppo_wm_v2'
    contact_force_head: bool = True
    nominal_errors: dict = field(default_factory=lambda:dict(root_pos=.01,root_ori=.02,root_lin_vel=.1,root_ang_vel=.3,joint_pos=.1,joint_vel=3.14))
    wm_transition_mode: str = 'velocity_increment'
    wm_event_mode: str = 'factorized'
    wm_norm_samples: str = 'historical'
    wm_push_enabled: bool = True
    wm_experiment_metrics: bool = False
    wm_input_mode: str = 'physical'
    wm_geometry_mode: str = 'none'
    wm_height_spacing: float = 0.1  # Dynamics-only terrain grid; Actor/Critic/rewards unchanged.
    # Retained checkpoint argument only; v3 always uses nominal-error valid-step mean.
    wm_go2_loss_reduction: bool = False
    coherent_wheel_exploration: bool = True
    upgrade_from_checkpoint: bool = False
    upgrade_critic_warmup_iters: int = 500
    hist: int = 6
    controlled_wheel_probes: bool = False
    controlled_probe_fraction: float = .125
    controlled_probe_amplitude: float = .05
    controlled_probe_min_steps: int = 1
    controlled_probe_max_steps: int = 8
    controlled_probe_min_upright: float = .95
    explore_leg_std: float = 0.6
    explore_wheel_std: float = 1.0
    # Legacy checkpoint fields; failure-rate rollback is no longer supported.
    collapse_guard: bool = False
    guard_window_steps: int = 100
    collapse_failure_rate: float = 0.01
    healthy_failure_rate: float = 0.002
    guard_critic_warmup_iters: int = 50


@dataclass
class RoughVelocityWmConfig(VelocityWmConfig):
    """Reserve extra memory headroom for the rough-terrain world model."""

    cuda_graph_updates: bool = False


def velocity_wm_config(**kwargs):
    # Explicit CLI and checkpoint values override the selected terrain defaults.
    task_id = kwargs.get("task_id", VelocityWmConfig.task_id)
    config = RoughVelocityWmConfig if "-Rough-WM" in task_id else VelocityWmConfig
    return config(**kwargs)
