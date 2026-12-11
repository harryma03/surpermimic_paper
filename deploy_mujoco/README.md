# D5W MuJoCo sim2sim

将 Isaac Lab 中训练的 D5W EVT3 策略导出后，在 CPU MuJoCo 中运行。支持普通 PPO 和本体感知 Flat/Rough WM，策略输入为六帧 × 61 维观测，输出为 16 维动作。当前入口不支持视觉 WM。

**以下命令均在项目根目录执行**，所有 `/absolute/path/...` 都需要替换成实际文件路径。运行已导出的策略不需要启动 Isaac Lab；本仓库不附带训练好的策略，旧日志和 checkpoint 已清理。

## 安装依赖

```bash
conda activate basic-loco-lib
pip install -e "source/basic_loco_lib[deploy]"
pip install scipy
```

ONNX 推理使用 `onnxruntime`；TorchScript 推理和 WM checkpoint 自动导出还需要 `torch`。复杂地形生成需要 `scipy`。图形模式需要桌面显示，键盘窗口使用 GLFW，速度滑条使用 Tk。无桌面环境请使用 `--headless`。

## 导出训练策略

PPO 导出需要 Isaac Lab 环境。任务 ID、物理后端必须和训练保持一致：

```bash
# 示例：平地 Newton + Warp PPO
python scripts/rsl_rl/play.py \
  --task D5W-EVT3-Velocity-Flat-PPO-Warp \
  --checkpoint /absolute/path/model_10000.pt \
  --num_envs 1 --export_only --viz none
```

标准 PPO 任务使用训练时的 `presets=newton` 或 `presets=physx`；Warp 任务无需该参数。

```bash
# 普通 WM：导出均值 Actor，不启动模拟器
python scripts/velocity_wm.py export \
  --checkpoint /absolute/path/last.pt --onnx
```

输出在 checkpoint 相邻的 `exported/` 中。WM 导出时请将 `metadata.json` 与 `policy.pt` / `policy.onnx` 一起保留。`--policy` 接受导出的策略，不能直接传训练 checkpoint。

## 平地运行

```bash
# MuJoCo 图形界面与速度滑条
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/policy.onnx

# 键盘控制
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/policy.onnx --keyboard --duration 300

# 无界面、固定指令、保存 JSON 报告
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/policy.onnx \
  --headless --duration 30 --command 0.5 0 0 \
  --report /tmp/d5w_flat.json
```

`d5w` 是 `d5w_evt3` 的别名。`--command VX VY WZ` 分别表示机器人坐标系的前进速度、左移速度（m/s）及左转角速度（rad/s）。普通入口默认平地、运行 30 秒。

键盘模式先点击窗口获取焦点。W/S 调整前进速度，A/D 调整横向速度，Q/E 调整转向速度；每次按键增减 0.2，松开不会自动停车。空格清零，R 复位，Esc 退出；F 切换跟随视角，鼠标拖动旋转或平移，滚轮缩放。

## Titatit 播放

```bash
# 直接播放复杂地形 WM checkpoint，自动导出并选择 Titatit 模型
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --checkpoint /absolute/path/last.pt

# 播放已导出的 Titatit 策略，默认使用平地
python deploy_mujoco/task/velocity/deploy_mujoco.py titatit \
  --policy /absolute/path/exported/surpermimic_policy.pt
```

Titatit 使用 500 Hz PD 和 50 Hz 策略。MuJoCo 保留训练 URDF 的关节轴、碰撞几何和电池惯量，机身和大腿外观采用减面的 STL。

## 复杂地形运行

通用入口可运行 PPO 或普通 WM：

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/policy.onnx \
  --terrain mixed --difficulty 0.2 --keyboard --duration 300
```

Rough WM 专用入口可直接接收 checkpoint，先自动导出 Actor 再启动模拟器，默认混合地形、键盘控制、运行 600 秒：

```bash
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --checkpoint /absolute/path/rough_wm/last.pt

# 也可以使用已导出的 Rough WM 策略，旁边必须有 metadata.json
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --policy /absolute/path/exported/policy.pt \
  --terrain stairs_up --difficulty 0.2
```

`--terrain` 支持 `flat`、`mixed`、`rough_flat`、`slope_up`、`slope_down`、`wave`、`stairs_up`、`stairs_down`、`discrete`。`--difficulty` 范围为 0～1，默认 0.3。`--no-keyboard` 可切回原生查看器和速度滑条。

## 固定工况与 PPO / WM 对比

```bash
# 单策略固定工况；eval-warmup=0 保留启动阶段
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/policy.onnx \
  --headless --terrain mixed --difficulty 0.3 \
  --command 0.3 0 0 --duration 20 --seed 42 --eval-warmup 0 \
  --report /tmp/d5w_eval.json

# 使用共同的训练奖励配置比较两种策略
python deploy_mujoco/task/velocity/compare_d5w_sim2sim.py \
  --ppo /absolute/path/ppo/exported/policy.onnx \
  --wm /absolute/path/wm/exported/policy.onnx \
  --reward-env /absolute/path/run/params/env.yaml \
  --reward-profile rough --terrain mixed --difficulty 0.3 \
  --duration 20 --seeds 42 43 44 --output logs/sim2sim/comparison
```

`--reward-env` 指向实际保存的训练 `env.yaml`；不同训练入口的保存位置可能不同。对比工具输出原始报告、运行日志、`summary.csv` 和 `summary.json`。`--command VX VY WZ` 可重复传入以指定多组命令。

JSON 报告含跟踪误差、奖励分项、碰撞、机械功率和失败信息。单策略默认排除前 2 秒计分，对比工具默认保留启动段。MuJoCo 的接触、地形和随机化条件与训练不同，报告中的回报不能直接视为训练回报或纯迁移损失。

更多策略协议、台阶起点设置、报告字段及批处理说明见 [D5W 详细文档](task/velocity/d5w_evt3/README.md)。批处理 `run_d5w_suite.py` 需要自行准备 manifest，历史评估结果与 manifest 已随旧日志清理。

## 文件入口

| 路径 | 用途 |
| --- | --- |
| `task/velocity/deploy_mujoco.py` | D5W 通用启动入口 |
| `task/velocity/d5w_sim2sim.py` | 策略加载、控制循环和报告 |
| `task/velocity/d5w_wm_rough.py` | Rough WM 自动导出与键盘运行 |
| `task/velocity/d5w_rough_terrain.py` | 复杂地形生成 |
| `task/velocity/compare_d5w_sim2sim.py` | PPO / WM 固定工况对比 |
| `task/velocity/run_d5w_suite.py` | manifest 批处理 |
| `task/velocity/d5w_evt3/` | 机器人 YAML、MJCF 与详细文档 |
| `tools/` | 查看器与速度控制工具 |

## 常见问题

- **策略维度不匹配**：确认导出的是当前 D5W 本体感知 Actor；视觉 WM 无法使用此入口。
- **缺少 metadata.json**：Rough WM 专用入口需要同目录元数据，重新执行 WM 导出并保留整个 `exported/` 目录。
- **无法打开窗口**：在有桌面显示的会话运行，或添加 `--headless`。
- **机器人摆腿或翻倒**：先在平地以低速运行，核对训练任务、观测历史排列、动作缩放及模型配置。自定义导出可用 `--history-layout frame` 或 `term` 明确指定排列。

完整运行参数：

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 --help
python deploy_mujoco/task/velocity/d5w_wm_rough.py --help
```


## 大场地与多档台阶

D5W通用入口新增`--terrain playground --map-tiles 5 --stair-heights-cm 5 10 12 15`，默认约40×40m。`--map-tiles 7/9`分别约56/72m；中心为平地，各方向有上下台阶，单级高度以cm指定。原`mixed`等地形生成规则不变。完整的当前模型启动命令见[中文README](../README_zh.md#新平地wmmujoco扩大场地与多高度台阶)。


`d5w_wm_rough.py`专用入口默认使用约56×56m的playground（7×7格），台阶默认5/10/12/15cm，直接传`--policy`即可。显式`--terrain mixed`仍是原小场地；`--map-tiles 9`可进一步扩大。通用入口的平地默认不变。
