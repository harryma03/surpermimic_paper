"""Default rough-terrain preset for velocity training."""

import isaaclab.terrains as terrain

from .simulation.terrain.gym_terrain import (
    D5wGymTerrainGenerator,
    D5wGymTerrainGeneratorCfg,
)


def rough_flat(difficulty, cfg):
    from isaaclab.terrains.height_field.hf_terrains import random_uniform_terrain
    cfg = cfg.copy()
    amplitude = 0.01 + 0.08 * difficulty
    cfg.noise_range = (-amplitude, amplitude)
    return random_uniform_terrain(difficulty, cfg)


BASIC_ROUGH_TERRAIN_CFG = D5wGymTerrainGeneratorCfg(
    class_type=D5wGymTerrainGenerator,
    size=(8.0, 8.0),
    border_width=25.0,
    num_rows=10,
    num_cols=20,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    curriculum=True,
    use_cache=False,
    sub_terrains={
        "rough_flat": terrain.HfRandomUniformTerrainCfg(
            proportion=0.2,
            function=rough_flat,
            noise_range=(-0.09, 0.09),
            noise_step=0.005,
            downsampled_scale=0.2,
        ),
        "slope_up": terrain.HfPyramidSlopedTerrainCfg(proportion=0.1, slope_range=(0.0, 0.7), platform_width=3.0),
        "slope_down": terrain.HfInvertedPyramidSlopedTerrainCfg(
            proportion=0.1,
            slope_range=(0.0, 0.7),
            platform_width=3.0,
        ),
        "wave": terrain.HfWaveTerrainCfg(proportion=0.1, amplitude_range=(0.1, 0.4), num_waves=3),
        "stairs_down": terrain.HfInvertedPyramidStairsTerrainCfg(
            proportion=0.2,
            step_height_range=(0.05, 0.25),
            step_width=0.31,
            platform_width=3.0,
        ),
        "stairs_up": terrain.HfPyramidStairsTerrainCfg(
            proportion=0.1,
            step_height_range=(0.05, 0.25),
            step_width=0.31,
            platform_width=3.0,
        ),
        "discrete": terrain.HfDiscreteObstaclesTerrainCfg(
            proportion=0.2,
            obstacle_height_range=(0.05, 0.25),
            obstacle_width_range=(1.0, 2.0),
            num_obstacles=20,
            platform_width=3.0,
        ),
    },
)
