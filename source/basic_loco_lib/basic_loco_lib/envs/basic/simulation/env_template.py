"""Shared D5W environment defaults for independently configured tasks."""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.managers import (SceneEntityCfg,
    EventTermCfg as EventTerm, TerminationTermCfg as DoneTerm, CurriculumTermCfg as CurrTerm)
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import SimulationCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, NewtonShapeCfg
from isaaclab_newton.physics.newton_collision_cfg import NewtonCollisionPipelineCfg
from isaaclab_physx.physics import PhysxCfg
from isaaclab_tasks.utils import PresetCfg
from basic_loco_lib.robots.d5w.collision import GYM_CONTACT_OFFSET, GYM_REST_OFFSET
from basic_loco_lib.robots.d5w.config import D5W_EVT3_CFG, LEG_NAMES, WHEEL_NAMES, JOINT_NAMES
from basic_loco_lib.envs import mdp
from basic_loco_lib.envs.basic.simulation.mdp import d5w
from basic_loco_lib.envs.basic.simulation.mdp.d5w_events import gym_randomize_material, gym_push_by_setting_velocity
from basic_loco_lib.envs.basic.simulation.mdp.d5w_command import D5wVelocityCommandCfg
from .observations import D5wObservationsCfg
from .scene_setup import configure_scene
from .terrain.gym_terrain import D5wGymTerrainImporter

from basic_loco_lib.envs.basic import BasicVelocityEnvCfg

LEGS = SceneEntityCfg("robot", joint_names=LEG_NAMES, preserve_order=True)
WHEELS = SceneEntityCfg("robot", joint_names=WHEEL_NAMES, preserve_order=True)
JOINTS = SceneEntityCfg("robot", joint_names=JOINT_NAMES, preserve_order=True)


@configclass
class PhysicsCfg(PresetCfg):
    # 4096 rough worlds exceeded 528k patches after startup; reserve 1M.
    physx: PhysxCfg = PhysxCfg(
        gpu_max_rigid_patch_count=2**20,
        # Convex mesh / 5 cm terrain contacts exceeded the default 64 MiB stack.
        gpu_collision_stack_size=2**28,
    )
    newton: NewtonCfg = NewtonCfg(
        default_shape_cfg=NewtonShapeCfg(
            gap=GYM_CONTACT_OFFSET - GYM_REST_OFFSET, margin=GYM_REST_OFFSET,
        ),
        solver_cfg=MJWarpSolverCfg(
            njmax=1024,
            nconmax=128,
            cone="pyramidal",
            impratio=1,
            integrator="implicitfast",
            ls_iterations=50,
            # Native contacts avoid MuJoCo heightfield per-pair contact truncation.
            use_mujoco_contacts=False,
        ),
        collision_cfg=NewtonCollisionPipelineCfg(reduce_contacts=True, max_triangle_pairs=2**22),
        num_substeps=1,
        debug_mode=False,
    )
    default = newton


@configclass
class RobotSceneCfg(InteractiveSceneCfg):
    terrain = TerrainImporterCfg(
        class_type=D5wGymTerrainImporter,
        prim_path="/World/ground", terrain_type="generator", terrain_generator=None,
        max_init_terrain_level=5, collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            static_friction=0.2, dynamic_friction=0.2, restitution=0.0,
            friction_combine_mode="max", restitution_combine_mode="average"),
    )
    robot: ArticulationCfg = D5W_EVT3_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/.*", history_length=1)
    # Gym reads the retained height array; no per-step terrain ray casts.
    height_scanner = None
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=750.0))


@configclass
class EventCfg:
    physics_material = EventTerm(
        func=gym_randomize_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.4, 1.25),
            "dynamic_friction_range": (0.4, 1.25),
            "restitution_range": (0.1, 1.0),
            "num_buckets": 64,
        },
    )
    base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "mass_distribution_params": (-2.0, 2.0),
            "operation": "add",
        },
    )
    link_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="(?!base_link$).*"),
            "mass_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base_link"),
            "com_range": {"x": (-0.02, 0.02), "y": (-0.02, 0.02), "z": (-0.03, 0.03)},
        },
    )
    reset_base = EventTerm(
        func=mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)},
            "velocity_range": {axis: (-0.5, 0.5) for axis in ("x", "y", "z", "roll", "pitch", "yaw")},
        },
    )
    reset_joints = EventTerm(
        func=mdp.reset_joints_by_scale,
        mode="reset",
        params={
            "position_range": (0.5, 1.5),
            "velocity_range": (0.0, 0.0),
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="reset",
        params={
            "asset_cfg": JOINTS,
            "stiffness_distribution_params": (0.8, 1.2),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=gym_push_by_setting_velocity,
        mode="interval",
        interval_range_s=(15.0, 15.0),
        is_global_time=True,
        params={"velocity_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0)}},
    )


@configclass
class CommandsCfg:
    base_velocity = D5wVelocityCommandCfg(
        asset_name="robot",
        resampling_time_range=(10.0, 10.0),
        heading_command=True,
        rel_heading_envs=1.0,
        rel_standing_envs=0.2,
        heading_control_stiffness=0.5,
        ranges=D5wVelocityCommandCfg.Ranges(
            lin_vel_x=(-1.6, 1.6),
            lin_vel_y=(-0.75, 0.75),
            ang_vel_z=(-1.5, 1.5),
            heading=(-3.14, 3.14),
        ),
    )


@configclass
class ActionsCfg:
    leg_position = mdp.JointPositionActionCfg(asset_name="robot", joint_names=LEG_NAMES,
        preserve_order=True, scale=0.5, use_default_offset=True)
    wheel_velocity = mdp.JointVelocityActionCfg(asset_name="robot", joint_names=WHEEL_NAMES,
        preserve_order=True, scale=15.0, use_default_offset=False)


@configclass
class TerminationsCfg:
    time_out = DoneTerm(func=d5w.gym_time_out, time_out=True)
    base_contact = DoneTerm(
        func=d5w.gym_base_contact,
        params={
            "threshold": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names="base_link"),
        },
    )
    below_terrain = DoneTerm(func=d5w.below_terrain)
    terrain_boundary = DoneTerm(func=d5w.terrain_boundary, time_out=True)


@configclass
class CurriculumCfg:
    terrain_levels = CurrTerm(func=mdp.terrain_levels_vel)


def make_scene(terrain_generator=None):
    """Create a scene with an independent copy of the selected terrain preset."""
    scene = RobotSceneCfg(num_envs=4096, env_spacing=3.0)
    if terrain_generator is not None:
        scene.terrain.terrain_generator = terrain_generator.copy()
    return scene


@configclass
class D5wVelocityEnvTemplate(BasicVelocityEnvCfg):
    """Common D5W settings composed with task-owned terrain and rewards."""

    sim: SimulationCfg = SimulationCfg(physics=PhysicsCfg())
    scene: RobotSceneCfg = make_scene()
    observations: D5wObservationsCfg = D5wObservationsCfg()
    actions: ActionsCfg = ActionsCfg()
    commands: CommandsCfg = CommandsCfg()
    terminations: TerminationsCfg = TerminationsCfg()
    events: EventCfg = EventCfg()
    curriculum: CurriculumCfg = CurriculumCfg()
    only_positive_rewards: bool = True
    wheel_action_mode: str = "velocity"
    command_effort_limits: tuple[float, float] = (150.0, 18.0)

    def __post_init__(self):
        super().__post_init__()
        configure_scene(self)


def configure_flat_scene(cfg):
    """Apply the common flat-terrain simulation settings."""
    # Retain the original flat-task capacity for existing comparisons.
    cfg.sim.physics.physx.gpu_max_rigid_patch_count = 10 * 2**15
    # Keep the completed flat experiments' contact path and solver budget.
    cfg.sim.physics.newton.collision_cfg = None
    cfg.sim.physics.newton.solver_cfg.use_mujoco_contacts = True
    cfg.sim.physics.newton.solver_cfg.njmax = 512
    cfg.sim.physics.newton.solver_cfg.nconmax = 64
    cfg.sim.physics.newton.solver_cfg.ls_iterations = 30
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.terrain.physics_material.static_friction = 1.0
    cfg.scene.terrain.physics_material.dynamic_friction = 1.0
    cfg.scene.terrain.physics_material.friction_combine_mode = "average"
    cfg.scene.height_scanner = None
    cfg.curriculum.terrain_levels = None


def configure_flat_env(cfg):
    """Apply the Basic flat scene, command and event defaults."""
    configure_flat_scene(cfg)
    cfg.terminations.terrain_boundary = None
    cfg.events.reset_base.params["pose_range"] = {}
    cfg.events.physics_material.params["static_friction_range"] = (0.0, 1.5)
    cfg.events.physics_material.params["dynamic_friction_range"] = (0.0, 1.5)
    cfg.commands.base_velocity.heading_command = False
    cfg.commands.base_velocity.rel_heading_envs = 0.0
    cfg.commands.base_velocity.ranges.heading = None
    cfg.commands.base_velocity.resampling_time_range = (8.0, 8.0)


PLAY_NUM_ENVS = 32
