# D5W 轮足训练与回放

本项目使用 Isaac Lab 训练 D5W EVT3 四轮足机器人，提供 RSL-RL PPO 和 SuperMimic（Velocity-WM）。训练后可以在 Isaac Lab 回放 checkpoint，或将策略导出到 MuJoCo 运行。

[English](README.md)

## 环境配置

训练使用 Python 3.12 和支持 CUDA 的 NVIDIA GPU。本机参考环境使用 Isaac Lab 源码提交 `e3f7d9ff1`（包版本 `28.0.0`）、Isaac Sim `6.2.0.0`、Newton `1.6.1`、Warp `1.17.0` 和 RSL-RL `5.5.1`。SuperMimic 启动器需要 Isaac Sim 导入 D5W 的 URDF，Newton + Warp 训练也使用这个导入流程。

已有可用的 Isaac Lab 环境时，激活后执行以下命令。`git lfs pull` 下载机器人资产，项目用可编辑方式安装。后续项目命令都从仓库根目录运行。

```bash
conda activate basic-loco-lib
cd /path/to/surpermimic-loco
git lfs install
git lfs pull
python -m pip install -e ./source/basic_loco_lib
python scripts/list_envs.py
```

从头安装时，在项目外的目录执行以下参考流程，再回到项目根目录执行上面的可编辑安装。本次文档更新未重新安装整套依赖。

```bash
conda create -n basic-loco-lib python=3.12 -y
conda activate basic-loco-lib
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
./isaaclab.sh -i 'isaacsim,newton,rl[rsl-rl],visualizer[viser]'
```

## 任务 ID 与后端

| 算法 | 地形 | 任务 ID | 后端 |
| --- | --- | --- | --- |
| PPO | 平地 | `D5W-EVT3-Velocity-Flat-PPO` | `presets=physx` / `presets=newton` |
| PPO | 复杂 | `D5W-EVT3-Velocity-PPO` | `presets=physx` / `presets=newton` |
| PPO | 平地 | `D5W-EVT3-Velocity-Flat-PPO-Warp` | Newton + Warp |
| PPO | 复杂 | `D5W-EVT3-Velocity-PPO-Warp` | Newton + Warp |
| WM | 平地 | `D5W-EVT3-Velocity-Flat-WM-{PhysX,Newton,Warp}` | 按后缀选择 |
| WM | 复杂 | `D5W-EVT3-Velocity-Rough-WM-{PhysX,Newton,Warp}` | 按后缀选择 |

WM 表格中的花括号要替换为一个后缀，例如 `D5W-EVT3-Velocity-Rough-WM-Warp`。WM 的无后缀任务使用 Newton。标准 PPO 通过 `presets=newton` 或 `presets=physx` 选后端，Warp 任务由 ID 选定后端。

## 训练

### PPO

下面两条分别启动平地和复杂地形的 Newton + Warp 训练。

```bash
python scripts/rsl_rl/train.py --task D5W-EVT3-Velocity-Flat-PPO-Warp \
  --num_envs 4096 --max_iterations 10000 --seed 1 --viz none

python scripts/rsl_rl/train.py --task D5W-EVT3-Velocity-PPO-Warp \
  --num_envs 4096 --max_iterations 20000 --seed 1 --viz none
```

### SuperMimic（Velocity-WM）

```bash
python scripts/velocity_wm.py train --task D5W-EVT3-Velocity-Flat-WM-Warp \
  --num_envs 4096 --iterations 10000 --seed 1 --viz none

python scripts/velocity_wm.py train --task D5W-EVT3-Velocity-Rough-WM-Warp \
  --num_envs 4096 --iterations 10000 --seed 1 --viz none
```

第一条查看最终配置，无需启动仿真。第二条在有 GPU 的环境里做短测，检查复杂地形 Warp 的采样、更新和保存。

```bash
python scripts/inspect_task.py --algorithm wm --task D5W-EVT3-Velocity-Rough-WM-Warp

python scripts/velocity_wm.py train --task D5W-EVT3-Velocity-Rough-WM-Warp \
  --num_envs 32 --smoke --viz none
```

PPO 的 checkpoint 在 `logs/rsl_rl/<experiment>/<run>/`，WM 的在 `logs/velocity_wm/<task>/<run>/`。恢复 PPO 时把 `RUN_DIRECTORY_NAME` 换成运行目录名，并沿用训练时的任务与后端。WM 默认从 checkpoint 读取任务和已保存的配置。

```bash
python scripts/rsl_rl/train.py --task D5W-EVT3-Velocity-PPO-Warp \
  --resume --load_run 'RUN_DIRECTORY_NAME' --checkpoint model_10000.pt --viz none

python scripts/velocity_wm.py train --checkpoint /path/to/wm/last.pt --viz none
```

复杂地形 WM 的高度采样实验可以用 `--wm_height_spacing 0.05` 或 `0.04` 启动新训练，恢复时需保持输入布局一致。需要可学习高斯探索时，可加 `--learn_action_std --collection_noise_std 0.5 --explore_fraction 0`。

<a id="d5w-play-mujoco"></a>

## Isaac Lab 回放

把示例 checkpoint 路径换成真实文件。PPO 要选原本训练的任务及后端。WM 默认使用 checkpoint 里的任务。`--viz viser` 启动浏览器可视化。

```bash
python scripts/rsl_rl/play.py --task D5W-EVT3-Velocity-PPO-Warp \
  --checkpoint /path/to/ppo/model_10000.pt --num_envs 1 --viz viser

python scripts/velocity_wm.py play --checkpoint /path/to/wm/last.pt \
  --num_envs 1 --steps 2000 --viz viser
```

## 策略导出与 MuJoCo 回放

先安装部署依赖，再导出策略。PPO 导出使用 Isaac Lab，WM 导出直接读取 checkpoint。导出文件在 checkpoint 同级的 `exported/` 目录。WM 的 `metadata.json` 和 `surpermimic_policy.onnx` 或 `surpermimic_policy.pt` 要放在一起。

```bash
python -m pip install -e './source/basic_loco_lib[deploy]'
python -m pip install scipy

python scripts/rsl_rl/play.py --task D5W-EVT3-Velocity-PPO-Warp \
  --checkpoint /path/to/ppo/model_10000.pt --num_envs 1 --export_only --viz none

python scripts/velocity_wm.py export --checkpoint /path/to/wm/last.pt --onnx
```

下面依次是平地 PPO、混合地形 WM，以及直接传入复杂地形 WM checkpoint 自动导出并播放。复杂地形 WM 专用入口默认使用较大的 `playground` 地形。

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /path/to/ppo/exported/policy.onnx --terrain flat --keyboard

python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /path/to/wm/exported/surpermimic_policy.onnx \
  --terrain mixed --difficulty 0.3 --keyboard --duration 300

python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --checkpoint /path/to/wm/last.pt
```

键盘模式中，W/S 控制前后速度，A/D 控制横移，Q/E 控制转向，空格清零，R 复位。只使用 CPU 做无窗口定速回放并记录报告：

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /path/to/wm/exported/surpermimic_policy.onnx \
  --terrain mixed --difficulty 0.3 --headless --command 0.3 0 0 \
  --duration 30 --report /tmp/d5w_mujoco.json
```

自定义台阶、固定工况与 PPO/WM 对比命令见 [MuJoCo 部署说明](deploy_mujoco/README.md)。

## 配置与扩展

D5W 的 PPO 和 SuperMimic 任务目录各自维护平地、复杂地形、奖励和训练参数覆盖。本体模型与 PD 在机器人配置中。速度指令、随机化、观测、动作和终止条件的修改位置见 [框架说明](source/basic_loco_lib/basic_loco_lib/README.md)，新增机器人见 [接入指南](source/basic_loco_lib/basic_loco_lib/tasks/README.md)。

项目基于 [Basic Loco Lib](https://github.com/PoplarCrystal/basic_loco_lib)、[Isaac Lab](https://github.com/isaac-sim/IsaacLab) 和 [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic)。许可见 [LICENCE](LICENCE)。
