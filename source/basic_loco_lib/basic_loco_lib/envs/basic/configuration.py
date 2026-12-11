"""Shared velocity environment and observation defaults."""

from collections.abc import Sequence

from isaaclab.envs import ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg, ObservationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass
from isaaclab.utils.noise import UniformNoiseCfg

from .. import mdp

DEFAULT_POLICY_HISTORY_LENGTH = 6


@configclass
class BasicVelocityEnvCfg(ManagerBasedRLEnvCfg):
    """Base timing for velocity tasks with task-supplied simulation and scene."""

    def __post_init__(self):
        self.decimation = 4
        self.episode_length_s = 20.0
        self.sim.dt = 0.005
        self.sim.render_interval = self.decimation

    def select_physics_backend(self, name: str) -> None:
        """Resolve a named physics preset before constructing the environment."""
        self.sim.physics = getattr(self.sim.physics, name)


@configclass
class BasicVelocityPolicyObsCfg(ObservationGroupCfg):
    """Proprioceptive policy observations in the default feature order."""

    history_length = DEFAULT_POLICY_HISTORY_LENGTH
    enable_corruption = True
    concatenate_terms = True

    velocity_commands: ObservationTermCfg = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
        scale=(2.0, 2.0, 0.25),
        clip=(-100.0, 100.0),
    )
    base_ang_vel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.base_ang_vel,
        scale=0.25,
        clip=(-400.0, 400.0),
        noise=UniformNoiseCfg(n_min=-0.2, n_max=0.2),
    )
    projected_gravity: ObservationTermCfg = ObservationTermCfg(
        func=mdp.projected_gravity,
        clip=(-100.0, 100.0),
    )
    joint_pos_rel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot")},
        clip=(-100.0, 100.0),
    )
    joint_vel_rel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.joint_vel,
        params={"asset_cfg": SceneEntityCfg("robot")},
        scale=0.05,
        clip=(-2000.0, 2000.0),
        noise=UniformNoiseCfg(n_min=-1.5, n_max=1.5),
    )
    last_action: ObservationTermCfg = ObservationTermCfg(func=mdp.last_action, clip=(-100.0, 100.0))
    gait_phase: ObservationTermCfg | None = None


@configclass
class BasicVelocityCriticObsCfg(ObservationGroupCfg):
    """Single-frame critic observations with optional task-specific terms."""

    history_length = 0
    enable_corruption = False
    concatenate_terms = True

    velocity_commands: ObservationTermCfg = ObservationTermCfg(
        func=mdp.generated_commands,
        params={"command_name": "base_velocity"},
        scale=(2.0, 2.0, 0.25),
    )
    base_ang_vel: ObservationTermCfg = ObservationTermCfg(func=mdp.base_ang_vel, scale=0.25)
    projected_gravity: ObservationTermCfg = ObservationTermCfg(func=mdp.projected_gravity)
    joint_pos_rel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.joint_pos_rel,
        params={"asset_cfg": SceneEntityCfg("robot")},
    )
    joint_vel_rel: ObservationTermCfg = ObservationTermCfg(
        func=mdp.joint_vel,
        params={"asset_cfg": SceneEntityCfg("robot")},
        scale=0.05,
    )
    last_action: ObservationTermCfg = ObservationTermCfg(func=mdp.last_action)
    gait_phase: ObservationTermCfg | None = None
    base_lin_vel: ObservationTermCfg = ObservationTermCfg(func=mdp.base_lin_vel, scale=2.0)
    height_measurements: ObservationTermCfg | None = None


@configclass
class BasicVelocityObservationsCfg:
    """Default policy and critic groups for a velocity task."""

    policy: BasicVelocityPolicyObsCfg = BasicVelocityPolicyObsCfg()
    critic: BasicVelocityCriticObsCfg = BasicVelocityCriticObsCfg()


def reorder_observation_terms(group: ObservationGroupCfg, order: Sequence[str]) -> None:
    """Reorder every active term before handing the group to the observation manager."""
    terms = {name: term for name, term in vars(group).items() if isinstance(term, ObservationTermCfg)}
    if len(order) != len(terms) or set(order) != terms.keys():
        raise ValueError(f"Order must list all active observation terms once: {tuple(terms)}")
    for name in terms:
        delattr(group, name)
    for name in order:
        setattr(group, name, terms[name])
