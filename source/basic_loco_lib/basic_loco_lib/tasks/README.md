# 接入新机器人

可以先接 PPO，再按需接 SuperMimic。仓库内把机器人本体放在 `robots/<robot>/`，训练任务放在 `tasks/<robot>/{ppo,surpermimic}/`。如果只是为 D5W 增加训练设置，直接复用现有本体即可。

## 1. 定义本体和资产

将 URDF、USD 和引用的网格放到 `assets/<robot>/`。在 `robots/<robot>/config.py` 定义 Isaac Lab 的 `ArticulationCfg`，配置模型路径、基座链接、初始姿态、关节顺序、执行器分组、PD、力矩和速度限制。环境需要用到的碰撞刚体与接触传感器也要确认名称和绑定。 [D5W 本体示例](../robots/d5w/config.py)

## 2. 定义训练配置

| 文件 | 配置内容 |
| --- | --- |
| `env_cfg.py` | 机器人场景、物理、动作映射、观测、奖励、命令、终止和随机化。 |
| `agent_cfg.py` | 继承算法配置后，覆盖任务的学习率、网络、批量和更新节奏。 |
| `task_cfg.py` | 注册任务 ID，关联环境、后端、学习器和可选的回放配置。 |
| `terrain_cfg.py` | 可选。需要自定义复杂地形时添加。 |

- **复用 D5W 接口**时，平地和复杂地形可以分别从 [BasicPpoRobotEnvCfg](../envs/basic/ppo/env_cfg.py) 或 [BasicWmRobotEnvCfg](../envs/basic/surpermimic/env_cfg.py) 继承，独立声明各自的配置。复杂地形可选用 [Basic 默认复杂地形](../envs/basic/terrain_cfg.py)。调整默认地形时，先复制预设再修改。
- **更换机器人结构**时，从 [BasicPpoEnvCfg](../envs/basic/ppo/__init__.py) 或 [BasicSuperMimicEnvCfg](../envs/basic/surpermimic/__init__.py) 开始，提供自己的仿真、场景和机器人绑定。可以从 [通用 MDP](../envs/mdp/) 选用观测和奖励项，核对关节顺序、传感器名称、观测缩放与历史布局。
- **学习器配置**分别继承 [BasicVelocityPpoCfg](../algo/ppo/agent_cfg.py) 和 [BasicVelocityWmCfg](../algo/surpermimic/velocity_cfg.py)。SuperMimic 的配置工厂需要接收启动器合并后的关键字参数。

## 3. 选择后端并注册

仓库内可以在 `tasks/<robot>/__init__.py` 调用本机器人的注册函数，供任务发现入口导入。外部 Python 包可以使用 `--task-module my_robot.tasks`，该模块在导入时执行自己的注册。 [任务发现入口](__init__.py) · [注册 API](registry.py)

以下示例复用 D5W 接口。假设同目录已定义 `MyFlatEnvCfg` 和 `MyPpoCfg`。

```python
from basic_loco_lib.envs.backends import make_ppo_env_cfg
from basic_loco_lib.tasks.registry import register_ppo_task

from .agent_cfg import MyPpoCfg
from .env_cfg import MyFlatEnvCfg

register_ppo_task(
    "MyD5W-Flat-PPO-v0",
    env="basic_loco_lib.envs.basic.simulation.standard:D5wEnv",
    env_cfg=make_ppo_env_cfg(MyFlatEnvCfg, "newton"),
    play_env_cfg=make_ppo_env_cfg(MyFlatEnvCfg, "newton", play=True),
    agent_cfg=MyPpoCfg,
)
```

两个后端工厂都接受 `physx`、`newton` 或 `warp`。使用 Warp 时，环境入口和机器人的动作、观测、奖励接口需匹配 Warp 适配器。不同结构的机器人可以先用 Isaac Lab 标准环境或自己的环境类。 [PPO 注册示例](d5w/ppo/task_cfg.py) · [SuperMimic 注册示例](d5w/surpermimic/task_cfg.py)

### SuperMimic 适配

`register_wm_task()` 还需提供 `learner`，可选 `wrapper` 和 `lifecycle`。复用通用学习器时，按照 [WM 接口约定](../algo/surpermimic/contracts.py) 提供真实状态、状态转移和想象 MDP。接入时核对：

- 真实与想象侧的动作映射、观测顺序、缩放和历史布局。动作数与关节数不同时显式声明 `action_dim`。
- 自动重置前保留终止状态，真实与想象侧的奖励及终止逻辑要对应。
- 盲走 Actor 的输入来自部署时可用的信息。Critic 和世界模型可以使用额外的仿真状态。
- 不同关节布局需要相应的运动学、环境桥接与导出适配。内置 D5W 导出按 D5W 的观测和动作顺序组织。

[D5W 环境桥接](../envs/basic/surpermimic/envs/velocity_env.py) · [D5W 想象 MDP](../envs/basic/surpermimic/diff/mdp.py)

## 4. 检查并训练

从仓库根目录执行，按实际注册的任务 ID 替换示例。仓库内已自动发现的任务可省略 `--task-module`。

```bash
python scripts/list_envs.py --task-module my_robot.tasks
python scripts/inspect_task.py --task-module my_robot.tasks --algorithm ppo --task MyRobot-Flat-PPO-v0
python scripts/rsl_rl/train.py --task-module my_robot.tasks --task MyRobot-Flat-PPO-v0 --num_envs 32 --max_iterations 1

python scripts/inspect_task.py --task-module my_robot.tasks --algorithm wm --task MyRobot-Flat-WM-v0
python scripts/velocity_wm.py train --task-module my_robot.tasks --task MyRobot-Flat-WM-v0 --num_envs 32
```

先确认加载的地形和后端，再用少量环境核对 reset、step、动作维度和奖励。SuperMimic 还应验证真实触发世界模型更新和 Actor/Critic 更新，并检查 checkpoint 能否恢复。

返回 [训练框架说明](../README.md)。
