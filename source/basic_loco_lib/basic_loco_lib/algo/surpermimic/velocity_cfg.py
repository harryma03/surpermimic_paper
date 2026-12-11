"""Shared learner defaults for velocity world-model tasks."""

from dataclasses import dataclass

from basic_loco_lib.algo.surpermimic.learner import MimicWmConfig


@dataclass
class BasicVelocityWmCfg(MimicWmConfig):
    """Base configuration for task-specific velocity WM learners."""

    seed: int = 1
    iterations: int = 10000
    task_id: str = ""
    console_interval: int = 10
    verbose_console: bool = False
    diagnostics_interval: int = 10  # 1 restores full per-update diagnostic sampling.
    compile: bool = True  # --no-compile retains the eager baseline; resume reads its saved setting.
    compile_imagination: bool = True
    imagination_precision: str = "fp32"
    imagination_tf32: bool = True
    pi_batch: int = 4096
    wm_batches: int = 5
    wm_hidden: tuple[int, ...] = (1024, 1024, 1024)
    cuda_graph_updates: bool = True
    policy_hidden: tuple[int, ...] = (512, 256, 128)
    critic_hidden: tuple[int, ...] = (512, 256, 128)
    network_style: str = "ppo"

    # Optimization, exploration and diagnostics defaults. Tasks can override these.
    inference_only: bool = False  # Runtime Play mode; training still requires held-out environments.
    actor_normalization: bool = False
    critic_normalization: bool = False
    collection_noise_std: float = 0.2
    learn_action_std: bool = False  # Deterministic imagination; Gaussian noise is collection-only.
    explore_fraction: float = 0.0
    explore_theta: float = 2.0
    wm_only_iters: int = 200
    critic_warmup_iters: int = 100
    actor_ramp_iters: int = 500
    actor_lr_scale: float = 1.0
    actor_updates_per_iteration: int = 1
    gradient_diagnostics_interval: int = 500  # Independent small eager probe.
    gradient_diagnostics_batch: int = 128
    ckpt_every: int = 500

    # World-model fitting, replay and validation.
    validation_stride: int = 16
    validation_every_updates: int = 10
    wm_ready_threshold: float = 10.0
    wm_readiness_gate: bool = False
    horizon_validation: bool = False
    contact_force_loss_weight: float = 1.0
    learned_termination: bool = False
    lr_schedule: str = 'constant'
    critic_context: bool = False
    event_replay: bool = False
    wm_prioritized_fraction: float = .25
    wm_archive_fraction: float = .25
    archive_capacity: int = 10000
    archive_keep_probability: float = .02
    exploration_rewarmup_iters: int = 200
