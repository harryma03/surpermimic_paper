# Basic Loco Lib

基于 Isaac Lab 的 D5W EVT3 四轮足速度跟踪训练框架。内置 RSL-RL PPO 和 SuperMimic，两套任务均支持平地、复杂地形、PhysX、Newton 和 Newton + Warp。

## 目录结构

| 位置 | 职责 |
| --- | --- |
| [assets/](assets/) 和 [robots/d5w/](robots/d5w/) | 模型资源、初始姿态、关节顺序、PD、电机和碰撞配置。 |
| [envs/basic/ppo/](envs/basic/ppo/) 和 [envs/basic/surpermimic/](envs/basic/surpermimic/) | 各自的 Basic 环境与 D5W 平地参考任务。SuperMimic 目录还包含 D5W 状态桥接、运动学、想象奖励和导出。 |
| [envs/basic/simulation/](envs/basic/simulation/) 和 [envs/mdp/](envs/mdp/) | 共用仿真实现和可复用的观测、奖励、命令、随机化及课程。默认复杂地形在 [terrain_cfg.py](envs/basic/terrain_cfg.py)。 |
| [envs/backends.py](envs/backends.py) | 根据任务选择构建对应后端配置。 |
| [algo/ppo/](algo/ppo/) 和 [algo/surpermimic/](algo/surpermimic/) | 两套算法各自的通用训练组件和超参。 |
| [tasks/d5w/](tasks/d5w/) | 具体的 PPO 与 SuperMimic 任务，包括平地和复杂地形、奖励、训练参数覆盖和任务注册。 |
| [utils/](utils/) | 训练配置的部署导出。 |

仓库根目录的启动脚本根据任务 ID 加载环境和学习器。PPO 使用仿真采样的轨迹更新 Actor 和 Critic。SuperMimic 用仿真状态转移拟合世界模型，再从回放状态展开想象轨迹并更新 Actor 和 Critic。 [PPO 入口](../../../scripts/rsl_rl/train.py) · [SuperMimic 入口](../../../scripts/velocity_wm.py)

## 调参位置

| 修改内容 | 文件 |
| --- | --- |
| 机器人关节、默认姿态和 PD | [robots/d5w/config.py](robots/d5w/config.py) |
| 奖励、地形、速度指令和环境覆盖 | [PPO env_cfg.py](tasks/d5w/ppo/env_cfg.py) · [SuperMimic env_cfg.py](tasks/d5w/surpermimic/env_cfg.py) |
| 网络、学习率、批量和更新参数 | [PPO agent_cfg.py](tasks/d5w/ppo/agent_cfg.py) · [SuperMimic agent_cfg.py](tasks/d5w/surpermimic/agent_cfg.py) |
| 任务 ID、地形与后端组合 | [PPO task_cfg.py](tasks/d5w/ppo/task_cfg.py) · [SuperMimic task_cfg.py](tasks/d5w/surpermimic/task_cfg.py) |

每套任务的环境配置按平地、复杂地形顺序排列。两个环境直接继承对应的 Basic 机器人环境，分别在 `FlatRewardsCfg` 和 `RoughRewardsCfg` 声明奖励。修改 SuperMimic 的奖励公式或参数时，同时核对 [想象侧奖励](envs/basic/surpermimic/diff/mdp.py)。

各任务的速度范围和重采样时间在 `FlatCommandsCfg`、`RoughCommandsCfg` 调整，随机化在 `FlatEventsCfg`、`RoughEventsCfg` 调整。平地直接采样转向角速度，复杂地形采样目标航向并按角速度范围限幅。

## 查看实际配置

在仓库根目录运行：

```bash
python scripts/list_envs.py
python scripts/inspect_task.py --algorithm ppo --task D5W-EVT3-Velocity-Flat-PPO presets=physx
python scripts/inspect_task.py --algorithm wm --task D5W-EVT3-Velocity-Rough-WM-Newton
```

安装、训练和部署见 [项目中文说明](../../../README_zh.md)。新增机器人见 [机器人接入指南](tasks/README.md)。
