# D5W EVT3 MuJoCo sim2sim

在仓库根目录运行。适用于当前 `D5W-EVT3-Velocity[-Flat][-PPO]`
及 Flat/Rough WM（含 Warp）策略。模型默认使用平地；Rough 策略也先在平地检查。
运行不需要启动 Isaac Lab，Python 环境需要 `mujoco numpy pyyaml`，
ONNX 需要 `onnxruntime`，TorchScript 需要 `torch`；图形模式还需 Tk 和桌面显示。
目录级快速开始见 [sim2sim 使用说明](../../../README.md)。

## 导出策略

普通 PPO：沿用项目导出脚本（需要 Isaac Lab 环境），指定真实 checkpoint：

```bash
python scripts/rsl_rl/play.py --task D5W-EVT3-Velocity-Flat-PPO \
  --checkpoint /absolute/path/model_10000.pt --num_envs 1 --viz none --export_only
```

WM：导出不启动模拟器，checkpoint 相邻的 `exported/` 下会生成策略和 metadata：

```bash
python scripts/velocity_wm.py export --checkpoint /absolute/path/last.pt --onnx
```

## 运行

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/policy.onnx

# 无界面、固定速度指令、保存结果
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /absolute/path/exported/surpermimic_policy.pt \
  --headless --duration 30 --command 0.5 0 0 --report /tmp/d5w_rollout.json
```

图形模式会打开 MuJoCo viewer 和速度滑条，默认运行 30 秒，
`--duration 300` 可延长。`d5w` 是 `d5w_evt3` 的别名。
`--delay 0/1/2` 指定控制周期延迟（默认 0）；`--seed` 固定步态随机数。
默认关闭装配误差、观测噪声和训练域随机化，使用标称电机参数。
这些设置用于确定性迁移检查，不等同于训练中的随机化评估。

## 策略协议

- 16 维动作：FL、FR、RL、RR 各三个腿关节，然后四个轮关节。
- 原始动作截断到 ±10。腿目标为默认位置 + 0.5 × 动作；轮速目标为 15 × 动作。
- 腿 PD 为 60/3，轮速度增益为 0.5；每个物理步应用额定力矩及 DC 速度力矩包络。
- 物理步长 0.005 秒，decimation 4，策略 50 Hz。
- 单帧 61 维：command × [2,2,0.25]、本体系角速度 × 0.25、重力投影、
  关节相对位置（轮角清零）、关节速度 × 0.05、上一原始动作、四维 gait sin/cos。
- 历史六帧，时间从旧到新，重置时用首帧填满，与当前 Isaac Lab CircularBuffer 一致。
- 新版 SuperMimic 的 `surpermimic_policy.onnx` 和 `surpermimic_policy.pt` 使用
  从新到旧、腿轮交错的 walking 布局。MuJoCo 自动重排输入和输出。
- 历史导出的 `obs_history` ONNX 使用从旧到新的逐帧排列。历史导出的
  `obs` ONNX 和普通 TorchScript 使用按观测项排列的历史。
  自定义历史导出可用 `--history-layout frame|term` 显式指定。

  旧 `D5W_Train` 的策略观测及历史协议不同，不能直接混用。

`scene.xml` 保留原D5W的视觉STL，碰撞体、合并后的名义惯量及自碰撞过滤已按训练URDF/单环境Newton模型核对；四个轮子的接触几何为半径0.098m、宽0.045m的圆柱，视觉网格不参与碰撞。采用复杂地形Newton对应的100/50求解迭代、pyramidal锥、impratio=1，轮子condim=3。运行没有训练域随机化，名义摩擦与实际随机化实例不完全相同；CPU MuJoCo接触与训练Newton碰撞管线仍有差异。

角速度观测使用`mj_objectVelocity(..., mjOBJ_BODY, ..., flg_local=0)`取得世界向量，再用`data.xmat`显式转入机身坐标系。不能直接用`mjOBJ_BODY + flg_local=1`：它返回的是主惯量坐标系，D5W的该坐标系与机身明显不同，会导致策略大幅摆腿、翻倒。

`--xml /absolute/path/scene.xml` 可载入自定义地形，需保留机器人关节名、free joint `root`、
`base_link` 和直接 torque motor。

结果 JSON 包含仿真时间、指令、本体系平均速度、机身高度、最大力矩及 MuJoCo 警告计数。
复杂地形检查命令见下节。


## WM复杂地形＋键盘控制

专用入口：`deploy_mujoco/task/velocity/d5w_wm_rough.py`。在仓库根目录运行，
仅支持当前盲视WM的366维、六帧历史Actor；不需要加载世界模型或启动Isaac Lab。
除前面的依赖外，地形生成还需要`scipy`；键盘模式不需要Tk。

```bash
# RUN_DIR替换为实际复杂地形WM运行目录；自动导出均值Actor并启动MuJoCo
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --checkpoint logs/velocity_wm/D5W-EVT3-Velocity-Rough-WM-Warp/RUN_DIR/last.pt

# 使用已经导出的策略（同目录需有metadata.json）
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --policy /absolute/path/exported/surpermimic_policy.pt --terrain stairs_up --difficulty 0.2

# 无界面固定指令测试，保存跟踪误差、姿态和MuJoCo警告
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --policy /absolute/path/exported/surpermimic_policy.pt --headless \
  --terrain mixed --difficulty 0.2 --duration 30 --command 0.3 0 0 \
  --report /tmp/d5w_wm_rough.json
```

默认打开MuJoCo窗口，运行600秒。先点击 `Velocity command` 窗口获得焦点，按键逐次增减速度，
不是按住移动、松开停止：

| 按键 | 功能 |
|---|---|
| W / S | 前进速度vx增加 / 减少0.2 m/s |
| A / D | 左向速度vy增加 / 减少0.2 m/s |
| Q / E | 左转角速度wz增加 / 减少0.2 rad/s |
| 空格 | 三维指令清零 |
| R | 复位机器人、历史观测、动作队列和步态，并清零指令 |
| Esc | 退出 |

速度自动限制到YAML配置范围，指令为机器人坐标系速度。两种模式都显示速度滑条和 MuJoCo 原生菜单。
`--terrain`可选`mixed`（3×3混合地形，中央为平地，另附一列台阶）、`rough_flat`、`slope_up`、`slope_down`、
`wave`、`stairs_up`、`stairs_down`、`discrete`或`flat`；`--difficulty`为0～1，默认0.3。
单块地形约8×8米。混合地图的中央平地使用有限盒体，台阶使用逐级盒体，其余地块使用分块高度场。单独选择 `stairs_up` 或 `stairs_down` 时也使用逐级盒体。地形使用训练中的NumPy高度样本规则，
水平5cm、高度量化5mm，但不加载训练课程或域随机化。MuJoCo高度场在网格间插值，
台阶陡面、机器人碰撞体、摩擦及求解器与训练后端并非完全一致。

JSON中的`tracking_mae/rmse`按vx、vy、wz排列；`posture_failure`是部署诊断
（机身原点离地小于0.2m或倾角超过70度），不是训练中的接触力终止判据。
数据包含落地、摔倒和复位阶段，不能直接作为与训练Reward一致的评估。
`total_simulated_seconds`为累计模拟时间，`simulated_seconds`为最后一次复位后的时钟。

测试文件已清理，可使用上面的无界面命令检查真实导出策略。
真实checkpoint的短时无界面运行可验证接口与数值，但不证明已经成功迁移；
如果出现摔倒或明显速度偏差，需要继续核对碰撞/接触和动力学差异。


### 2026-11-25部署坐标系修复验证

同一Rough-WM-Warp ONNX、相同0.3m/s指令、8秒平地受控测试，只修正速度坐标系：
yaw MAE从2.773降至0.0147rad/s，最大倾角从179.9降至10.84度，未再翻倒。
进一步对齐名义碰撞参数后，12秒混合地形（difficulty=0.2，指令0.3/0/0.2）
跟踪MAE约0.050/0.031/0.040，未触发姿态异常；12秒上台阶（difficulty=0.1）也未触发。
这是短时CPU无界面验证，不代表全部难度、速度或真实机器人均已通过。

### 本体感知 PPO / SuperMimic 统一评分

仅支持盲走本体感知策略：六帧 × 61 维 = 366 维输入，不含视觉或地形高度输入。
评分器独立使用地形高度、接触力等仿真真值计算奖励，不向 Actor 提供这些信息。

```bash
# 单策略：20 秒固定指令，保留启动段，输出完整回报和非任务评分
python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --policy /绝对路径/exported/policy.onnx --headless --no-keyboard \
  --terrain mixed --difficulty 0.3 --seed 42 --command 0.3 0 0 \
  --duration 20 --eval-warmup 0 --report /tmp/d5w_eval.json

# 两策略：共同评分配置，4 种固定命令 × 3 个种子，每个工况 20 秒
python deploy_mujoco/task/velocity/compare_d5w_sim2sim.py \
  --ppo /绝对路径/PPO/exported/policy.onnx \
  --wm /绝对路径/WM/exported/policy.onnx \
  --reward-env /绝对路径/训练目录/env.yaml \
  --reward-profile rough --terrain mixed --difficulty 0.3 \
  --duration 20 --seeds 42 43 44 --output logs/sim2sim/rough_comparison_01
```

输出目录必须为空或不存在，避免覆盖、混入旧实验。单策略自动寻找 `exported/` 上一级的
`env.yaml` 或 `params/env.yaml`；也可用 `--reward-env` 显式指定。共同对比必须显式指定
一份配置，并先确认它与两个训练任务一致。如果未找到配置，使用当前 flat/rough 标称权重，
报告会明确记录来源；出现不支持的启用奖励项会报错，不会默默少算总分。
不需要启动 Isaac Lab。不会重新训练或加入动作探索噪声。

**报告字段：**

| JSON `evaluation` 字段 | 含义 |
| --- | --- |
| `full_reward_return` / `full_reward_mean_rate` | 全部奖励按控制周期积分 / 每秒均值；按训练配置逐步进行总奖励非负裁剪 |
| `non_task_return` / `non_task_mean_rate` | 去掉 `tracking_lin_vel`、`tracking_ang_vel` 后的加权和；不做非负裁剪，碰撞只算一次；通常为负，越接近零越好 |
| `reward_component_integrals` / `reward_component_mean_rates` | 所有训练奖励分项的加权积分 / 每秒均值，尚未作总奖励裁剪 |
| `tracking_mae` / `tracking_rmse` | vx、vy（m/s）、wz（rad/s）的跟踪误差 |
| `undesirable_contact_fraction` / `undesirable_contact_events` | 机身、thigh、calf 非预期碰撞时间占比 / 汇总碰撞开始次数；轮子正常触地排除 |
| `mean_absolute_mechanical_power_W` | 实际施加力矩的绝对机械功率，独立硬指标；奖励功率使用训练同款正功率与 computed torque |
| `scored_seconds` | 实际纳入计分的完整控制步时长 |

完整计分包括：速度跟踪、竖向/角速度、187 点平均机身高度、roll（平地另含 orientation）、
步态接触侧滑/摆动接触力、腿/轮关节速度和加速度、额定限幅后且速度饱和前的力矩、
正机械功率、动作变化率、碰撞、上下 CBF 限位、heading hip（当前权重为零）。
计分在物理积分后的控制步末进行，加速度使用前一控制步关节速度，动作变化使用未延迟的截断动作。
地形使用 yaw 旋转后 187 点的训练同款整数网格查询；自定义 XML 使用静态地形向下射线。

`non_task` **只删除两项速度跟踪奖励**，仍保留步态 shaping。若导师还要求去掉步态项，应先统一评分定义。
碰撞奖励按控制步末各指定身体的净接触力超过配置阈值（当前 0.1 N）计数；独立碰撞时长按物理步采样。
`collision_reward_integral` 是旧诊断字段的物理步积分，正式奖励分项请读 `reward_component_integrals.collision`。
`failure` 单独报告机身净接触力 >1 N、低于平均地形或有限地图越界。
默认固定时长、不自动重置或提前结束，跌倒后的状态仍计分；不能忽略失败率只看均值。
单策略可加 `--terminate-on-failure` 提前结束，此时回报长度不同，不要混入固定时长对比。

默认单策略 `--eval-warmup 2` 排除启动段；批量对比默认 0，便于保留完整启动过程。
键盘重置会重新计时 warmup，不清空累计报告，因此正式比较应使用无界面固定命令。
批量默认命令为静止、前进 0.5m/s、侧移 0.3m/s、转向 0.5rad/s，可重复传
`--command VX VY WZ` 自定义。`summary.csv` / `summary.json` 按命令输出种子均值、样本标准差、
失败比例，原始 JSON 和运行日志一并保留。评估种子改变地形和步态，不能代替多个训练种子。

**与训练 Reward 的比较限制：**
完整训练日志通常为探索/随机化/课程地形下的多回合平均回报；当前评估为确定性固定命令、
标称动力学和固定时长。即使都是 20 秒，其差值也不能单独归因于 sim2sim。
应先在原仿真器中关闭探索，使用同样命令/地形难度/时延/时长和计分方式评估，再与 MuJoCo 比较。
本工具没有新增原仿真器的统一评估入口，也不自动把日志 Reward 换算成迁移损失。
奖励公式已补齐，但 MuJoCo CPU 的接触管线、力值和高度场三角面仍不同于训练仿真；
限位来自部署 MJCF，报告保留公式权重签名、配置来源和限制条件，不能据此宣称逐步数值等价。

### 固定起点的台阶与多地形评估

`d5w_sim2sim.py` 支持 `--start-position X Y`、`--start-yaw RADIANS` 和
`--course-distance METERS`，出生高度仍自动叠加当地地形高度。
本项目 `stairs_up` 是正金字塔，`stairs_down` 是中央凹陷；对应的上/下坡也是正/负金字塔。
要检查沿 +x 的上台阶或下台阶，可从 x=-3、y=0 出发驶向中央，而不能默认从中央平台出发后仅按地形名字判断方向。
报告 `course` 包含实际前进距离、地形爬升/下降和进度达标标志，`trajectory` 保留每个控制步的位置/地形高度/倾角/轮接触数。
`completed` 是给定时间内的进度及稳定性条件，不是最大爬阶高度；未达到 2 米不一定意味着尚未登上顶平台。

历史评估日志、结果和 manifest 已随项目整理清理，不随仓库分发。
批处理工具 `run_d5w_suite.py` 仍保留，需要自行准备 manifest 并指定新的输出目录；
支持 `--resume`，仅在输出目录保存的 manifest 完全一致时复用已有报告。

### 键盘控制

`--keyboard` 在 `Velocity command` 滑条窗口启用 W/S、A/D、Q/E、R 和 Esc。
点击滑条窗口后按键，速度会同步显示在滑条上。MuJoCo 窗口保留原生菜单和相机操作。
