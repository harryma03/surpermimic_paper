"""Titatit variants of the D5W velocity task family."""

from basic_loco_lib.envs.backends import make_wm_env_cfg
from basic_loco_lib.robots.d5w.config import LEG_NAMES
from basic_loco_lib.tasks.registry import register_ppo_task
from basic_loco_lib.robots.titatit import (
    LEG_EFFORT_LIMIT,
    OFFICIAL_LEG_KD,
    OFFICIAL_LEG_KP,
    TITATIT_CFG,
    TITATIT_WHEEL_DC_CFG,
    WHEEL_DC_ACTION_SCALE,
    WHEEL_DC_NO_LOAD_SPEED,
    WHEEL_DC_STALL_EFFORT,
    WHEEL_EFFORT_LIMIT,
)

from ..d5w.ppo.task_cfg import register_tasks as register_ppo
from ..d5w.surpermimic.env_cfg import make_rough_env_cfg
from ..d5w.surpermimic.task_cfg import register_tasks as register_wm


def configure_titatit(cfg):
    cfg.scene.robot = TITATIT_CFG.replace(
        prim_path=cfg.scene.robot.prim_path,
        spawn=cfg.scene.robot.spawn.replace(asset_path=TITATIT_CFG.spawn.asset_path),
    )
    cfg.sim.dt = 0.002
    cfg.decimation = cfg.sim.render_interval = 10
    # Nominal flat-ground stance height from the default joint angles and wheel geometry.
    cfg.rewards.base_height.params["target_height"] = 0.4075
    cfg.actions.leg_position.scale = {
        name: 0.125 if name.endswith("_hip_joint") else 0.25 for name in LEG_NAMES
    }
    # This term transports the scaled command to the wheel actuator.
    cfg.actions.wheel_velocity.scale = 0.25
    cfg.wheel_action_mode = "pd_offset"
    cfg.command_effort_limits = (LEG_EFFORT_LIMIT, WHEEL_EFFORT_LIMIT)
    return cfg


def configure_titatit_wm(cfg):
    if cfg.scene.terrain.terrain_type == "generator":
        cfg.wm_base_clearance = "footprint_v1"
    return configure_titatit(cfg)


def configure_titatit_official_pd_wm(cfg):
    cfg = configure_titatit_wm(cfg)
    actuators = cfg.scene.robot.actuators
    cfg.scene.robot.actuators = {
        **actuators,
        "legs": actuators["legs"].replace(stiffness=OFFICIAL_LEG_KP, damping=OFFICIAL_LEG_KD),
    }
    cfg.record_nominal_pd_gains = True
    return cfg


def configure_titatit_official_pd_filter_wm(cfg):
    cfg = configure_titatit_official_pd_wm(cfg)
    cfg.action_filter_previous_weight = 0.2
    return cfg


def configure_titatit_wheel_dc_wm(cfg):
    cfg = configure_titatit_official_pd_wm(cfg)
    cfg.scene.robot.actuators = {
        **cfg.scene.robot.actuators,
        "wheels": TITATIT_WHEEL_DC_CFG.copy(),
    }
    cfg.actions.wheel_velocity.scale = WHEEL_DC_ACTION_SCALE
    cfg.wheel_action_mode = "velocity_dc"
    cfg.wheel_dc_envelope = (WHEEL_DC_NO_LOAD_SPEED, WHEEL_DC_STALL_EFFORT)
    return cfg


def register_tasks():
    register_ppo("Titatit", configure_titatit)
    def matched_rough_cfg():
        return configure_titatit_official_pd_filter_wm(make_rough_env_cfg())

    register_ppo_task(
        "Titatit-OfficialPD-Filter-Velocity-PPO-Warp",
        env="basic_loco_lib.envs.basic.simulation.warp_env:D5wEnvWarp",
        env_cfg=make_wm_env_cfg(matched_rough_cfg, "warp"),
        play_env_cfg=make_wm_env_cfg(matched_rough_cfg, "warp", play=True),
        agent_cfg="basic_loco_lib.tasks.d5w.ppo.agent_cfg:D5wPlainPPORunnerCfg",
    )
    register_wm("Titatit", configure_titatit_wm)
    register_wm("Titatit-OfficialPD", configure_titatit_official_pd_wm)
    register_wm("Titatit-OfficialPD-Filter", configure_titatit_official_pd_filter_wm)
    register_wm("Titatit-WheelDC", configure_titatit_wheel_dc_wm)
