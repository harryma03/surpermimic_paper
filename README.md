# surpermimic_paper

This snapshot includes the Titatit OfficialPD world-model ablation and its recorded training data. See [experiment documentation](docs/) and [logs](logs/).

The [Physical Input mechanism diagnostic](docs/iros_physical_diagnostics.md) uses the frozen Experiment 3 seed 1 checkpoints. See the [full evaluation summary](logs/iros_physical_diagnostics/seed1_eval101/diagnostic_summary.md) for results.

For TensorBoard, decompress any `events.out.tfevents.*.gz` file with `gzip -dk <file>` before loading its run. The log snapshot includes metrics, run configurations, and evaluation results. Model checkpoints and ONNX exports are stored separately from this repository.

## D5W locomotion

Train the D5W EVT3 wheeled quadruped in Isaac Lab using RSL-RL PPO or SuperMimic (Velocity-WM), then replay checkpoints in Isaac Lab or run exported policies in MuJoCo.

[中文说明](README_zh.md)

## Environment setup

Use a Python 3.12 environment with a CUDA-capable NVIDIA GPU for training. The local reference stack uses Isaac Lab source commit `e3f7d9ff1` (package `28.0.0`), Isaac Sim `6.2.0.0`, Newton `1.6.1`, Warp `1.17.0` and RSL-RL `5.5.1`. Isaac Sim is used for D5W URDF import in the WM launcher, including Newton + Warp runs.

If you already have a working Isaac Lab environment, activate it and install this repository in editable mode. Run all project commands from this repository's root.

```bash
conda activate basic-loco-lib
cd /path/to/surpermimic-loco
git lfs install
git lfs pull
python -m pip install -e ./source/basic_loco_lib
python scripts/list_envs.py
```

For a fresh source-based Isaac Lab environment, run the following in a parent directory, then return to the D5W repository and run the editable-install commands above. This uses the installer provided by the reference Isaac Lab checkout. The dependency installation from scratch has not been rerun for this README.

```bash
conda create -n basic-loco-lib python=3.12 -y
conda activate basic-loco-lib
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab
git checkout e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4
./isaaclab.sh -i 'isaacsim,newton,rl[rsl-rl],visualizer[viser]'
```

## Tasks and backends

| Algorithm | Terrain | Task ID | Backend |
| --- | --- | --- | --- |
| PPO | Flat | `D5W-EVT3-Velocity-Flat-PPO` | `presets=physx` / `presets=newton` |
| PPO | Rough | `D5W-EVT3-Velocity-PPO` | `presets=physx` / `presets=newton` |
| PPO | Flat | `D5W-EVT3-Velocity-Flat-PPO-Warp` | Newton + Warp |
| PPO | Rough | `D5W-EVT3-Velocity-PPO-Warp` | Newton + Warp |
| WM | Flat | `D5W-EVT3-Velocity-Flat-WM-{PhysX,Newton,Warp}` | Selected by suffix |
| WM | Rough | `D5W-EVT3-Velocity-Rough-WM-{PhysX,Newton,Warp}` | Selected by suffix |

For WM, replace the braces with one suffix, for example `D5W-EVT3-Velocity-Rough-WM-Warp`. Unsuffixed WM IDs select Newton. Standard PPO accepts `presets=newton` or `presets=physx`. Warp IDs select their own backend.

## Train

### PPO

These examples train flat then rough terrain as separate runs.

```bash
python scripts/rsl_rl/train.py --task D5W-EVT3-Velocity-Flat-PPO-Warp \
  --num_envs 4096 --max_iterations 10000 --seed 1 --viz none

python scripts/rsl_rl/train.py --task D5W-EVT3-Velocity-PPO-Warp \
  --num_envs 4096 --max_iterations 20000 --seed 1 --viz none
```

### SuperMimic (Velocity-WM)

```bash
python scripts/velocity_wm.py train --task D5W-EVT3-Velocity-Flat-WM-Warp \
  --num_envs 4096 --iterations 10000 --seed 1 --viz none

python scripts/velocity_wm.py train --task D5W-EVT3-Velocity-Rough-WM-Warp \
  --num_envs 4096 --iterations 10000 --seed 1 --viz none
```

To check a resolved config without running the simulator, use `inspect_task.py`. The second command runs a short rough-terrain smoke test on a GPU.

```bash
python scripts/inspect_task.py --algorithm wm --task D5W-EVT3-Velocity-Rough-WM-Warp

python scripts/velocity_wm.py train --task D5W-EVT3-Velocity-Rough-WM-Warp \
  --num_envs 32 --smoke --viz none
```

PPO checkpoints are under `logs/rsl_rl/<experiment>/<run>/`. WM checkpoints are under `logs/velocity_wm/<task>/<run>/`. To resume PPO, set `RUN_DIRECTORY_NAME` to the run folder and use the original task and backend. WM reads the task and saved options from its checkpoint.

```bash
python scripts/rsl_rl/train.py --task D5W-EVT3-Velocity-PPO-Warp \
  --resume --load_run 'RUN_DIRECTORY_NAME' --checkpoint model_10000.pt --viz none

python scripts/velocity_wm.py train --checkpoint /path/to/wm/last.pt --viz none
```

For terrain sampling experiments, WM accepts `--wm_height_spacing 0.05` or `0.04` for a fresh rough-terrain run. Use checkpoints with matching input layouts when resuming. `--learn_action_std --collection_noise_std 0.5 --explore_fraction 0` enables the learned Gaussian exploration variant.

<a id="d5w-play-mujoco"></a>

## Play in Isaac Lab

Replace the example checkpoint paths with your files. For PPO, match the task and backend used to train the checkpoint. For WM, the checkpoint supplies the task by default. Use `--viz viser` for browser playback.

```bash
python scripts/rsl_rl/play.py --task D5W-EVT3-Velocity-PPO-Warp \
  --checkpoint /path/to/ppo/model_10000.pt --num_envs 1 --viz viser

python scripts/velocity_wm.py play --checkpoint /path/to/wm/last.pt \
  --num_envs 1 --steps 2000 --viz viser
```

## Export and play in MuJoCo

Install the deployment dependencies, then export. PPO export uses Isaac Lab. WM export loads the checkpoint directly. Exported files go into `exported/` beside each checkpoint. Keep WM's `metadata.json` beside `surpermimic_policy.onnx` or `surpermimic_policy.pt`.

```bash
python -m pip install -e './source/basic_loco_lib[deploy]'
python -m pip install scipy

python scripts/rsl_rl/play.py --task D5W-EVT3-Velocity-PPO-Warp \
  --checkpoint /path/to/ppo/model_10000.pt --num_envs 1 --export_only --viz none

python scripts/velocity_wm.py export --checkpoint /path/to/wm/last.pt --onnx
```

The first example plays PPO on flat ground, the second plays an exported WM policy on mixed terrain, and the last exports a rough WM checkpoint automatically before starting playback. The dedicated rough WM launcher defaults to the larger `playground` terrain.

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /path/to/ppo/exported/policy.onnx --terrain flat --keyboard

python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /path/to/wm/exported/surpermimic_policy.onnx \
  --terrain mixed --difficulty 0.3 --keyboard --duration 300

python deploy_mujoco/task/velocity/d5w_wm_rough.py \
  --checkpoint /path/to/wm/last.pt
```

In keyboard mode, use W/S for forward speed, A/D for lateral speed, Q/E for yaw, Space to clear the command, and R to reset. For a CPU-only rollout without a viewer:

```bash
python deploy_mujoco/task/velocity/deploy_mujoco.py d5w_evt3 \
  --policy /path/to/wm/exported/surpermimic_policy.onnx \
  --terrain mixed --difficulty 0.3 --headless --command 0.3 0 0 \
  --duration 30 --report /tmp/d5w_mujoco.json
```

The deployment guide covers configurable stair heights, fixed-command comparisons and reports. [MuJoCo deployment](deploy_mujoco/README.md)

## Configuration and extension

The D5W task directories contain the per-algorithm flat and rough environment settings, rewards and training overrides. Robot models and PD belong to the robot configuration. See the package guides for where to change speed commands, randomization, observations, actions and terminations. [Architecture](source/basic_loco_lib/basic_loco_lib/README.md) · [Adding a robot](source/basic_loco_lib/basic_loco_lib/tasks/README.md)

Based on [Basic Loco Lib](https://github.com/PoplarCrystal/basic_loco_lib), [Isaac Lab](https://github.com/isaac-sim/IsaacLab) and [Uni-SuperMimic](https://github.com/Motphys/Uni-SuperMimic). See [LICENCE](LICENCE).
# surpermimic-loco-lib
