# IROS Experiments 2 and 3 · Titatit velocity tracking

Use Titatit Rough/Warp with the OfficialPD + Filter controller in every arm.
Leg gains are 25 and 0.625. Wheel gains are 10 and 0.5 with action scale 0.25.
The controller filters raw actions with weights 0.8 and 0.2 before the existing
delay queue. The four WM arms retain the same reward, curriculum, real-event
schedule and Actor/Critic architecture. The launcher sets full-state increments
for this experiment. Experiment 1 can still select velocity increments.
[Official Titatit configuration](https://github.com/DDTRobot/quadruped-wheel-titatit-rl/blob/main/configs/wheeled_titatit_constraint_him.py)

## Hypotheses

- H1. Resolving actually applied actions and dropping task-only inputs may improve dynamics inductive bias and policy gradients.
- H2. Separating known random events from deterministic fitting may improve model learning while retaining policy exposure to randomization.
- H3. These mechanisms may lower the cost of reaching matched locomotion performance.

These are hypotheses evaluated by the experiments.

## Experiment 3 · paired factorial

| Arm | WM input | Event model |
|---|---|---|
| A · Base-WM | legacy | monolithic |
| B · Physical-Only | physical | monolithic |
| C · Event-Only | legacy | factorized |
| D · Full-Method | physical | factorized |

Let \(f_\theta(s,a,c)\) predict the next physical state via the shared
full-state increment integration. Legacy supplies the current filtered command
before queue selection plus the existing context. Physical selects the applied
filtered command from that queue and masks the command, queue, delay and other
task-only inputs. Thus the physical effect measures the joint contribution of
action selection and input masking.

During a continuous episode, factorized fits \(s_1^{phys}\), masks a window
from its first push, evaluates imagined reward and survival at the predicted
pre-push state, then applies an explicit seeded random horizontal velocity
replacement to the state carried into the next step. Monolithic fits
\(s_1^{obs}\), keeps push rows eligible, and carries its prediction into the
next step directly. The monolithic reward and survival heads receive the
post-push prediction on push steps. The simulator supplied pre-push reward and
termination, so these heads have a timing approximation on those steps. The
monolithic MLP receives no future kick magnitude. Both modes generate the same
imagination randomness tensor and advance commands, gait, action history and
observation noise through the same code.

Warp computes physical reward and termination before the reset, command update
and interval event. Terminal/timeout rows always use the captured pre-reset
successor. A kick after a reset belongs to the new episode. The historical
factorized fit mask still excludes a reset row on a coincident scheduled kick,
while diagnostics count only kicks belonging to the scored transition.
A window can include its terminal successor and excludes subsequent steps.
The number of real interactions is identical by construction for fresh arms.
Eligible target counts can differ and are part of the event-factor treatment.
Replay adds one boolean per transition in instrumented WM arms. Both successors
are transient and available to fresh evaluation.

Historical normalization included otherwise masked transitions while excluding
held-out environments. The default retains this behavior. Experiment runs use
`--wm_norm_samples valid` to exclude masked rows and held-out environments
from both input and output statistics. An empty selected batch leaves both
normalizers unchanged. Contact-force and termination auxiliary objectives and
WM fitting share the cumulative replay mask.

## Commands

Start in the repository root. These commands start fresh runs.

```bash
# Preview all four commands for a single seed
DRY_RUN=1 SEEDS=1 scripts/experiments/iros_exp3_factorization_ablation.sh

# Run one arm or the complete paired experiment
GROUP=physical_factorized SEEDS=1 scripts/experiments/iros_exp3_factorization_ablation.sh
SEEDS="1 2 3" NUM_ENVS=4096 ITERATIONS=10000 scripts/experiments/iros_exp3_factorization_ablation.sh
```

The four arms use 4,096 environments, seed-paired Actor/Critic initialization,
1,000 buffer steps, 64 collection warmup steps, UTD 0.4, five WM optimizer steps
per iteration, 2,048 WM windows per update, window 8, imagination horizon 32
and 4,096 imagined starts per policy update. Each fresh 10,000-iteration WM run
collects 102,662,144 transitions, including warmup.

## Experiment 2 · same-task comparators

Use A and D from Experiment 3. The PPO registry entry uses the same simulator
environment config, including the real manager reward callbacks. PPO retains
its RSL-RL runner and 24-transition rollout. 1,044 PPO updates give 102,629,376
transitions with 4,096 environments. Compare at common real interaction budgets.

```bash
python scripts/rsl_rl/train.py --task Titatit-OfficialPD-Filter-Velocity-PPO-Warp \
  --device cuda:0 --num_envs 4096 --seed 1 --max_iterations 1044 --viz none \
  --run_name iros_exp2_seed1

python scripts/velocity_wm.py train --task Titatit-OfficialPD-Filter-Velocity-Rough-WM-Warp \
  --device cuda:0 --num_envs 4096 --iterations 10000 --seed 1 --viz none \
  --wm_transition_mode full_state_increment --wm_input_mode legacy --wm_event_mode monolithic \
  --no-wm_push_enabled --wm_norm_samples valid --wm_experiment_metrics \
  --log_dir logs/iros_exp2/no_push/seed_1
```

No-Push disables the physical velocity overwrite and imagined push while
leaving the event scheduler, other domain randomization and PPO-aligned context
in place. This is a task-adapted SuperMimic-style reference. Its training
distribution differs from A and D by design. Use an explicitly specified
common test push protocol for the frozen policies.

The public SuperMimic work trains reference-conditioned humanoid G1 tracking
on MuJoCo Warp. It shares the online replay, autoregressive WM fitting and
BPTT/critic structure. Its motion-reference reward, return-based resets,
generalized/maximal state variants and learned survival head differ from our
Titatit velocity tracking, terrain curriculum, 44D full-state increments
(or 22D velocity increments), weighted physical state error, contact-force
auxiliary head and default analytic termination. The paper reports 10×2,048 WM windows per update versus our 5×2,048,
dynamics hidden widths of 2,048×3 versus 1,024×3, and a cosine LR schedule
versus the task's constant LR. Horizon 32, fit window 8, replay size 1,000
per environment, UTD 0.4, and short-rollout returns with GAE critic targets
are shared choices. This task uses 64 initial control steps, 200 WM-only
iterations, 100 critic warmup iterations and an Actor LR ramp with the local
Adam loop. Appendix D describes joint online updates and return-biased
motion resets. The reported runs use H100 and MuJoCo Warp, whereas the local
protocol uses RTX 4090 and Isaac Lab Warp. Appendix A.3 explicitly excludes
random root-velocity perturbations. The paper's velocity-encoder study also uses joint training with a
motion interface. [Public implementation](https://github.com/HybridRobotics/supermimic) ·
[Paper, §3 and appendices](https://arxiv.org/pdf/2610.28480)

## Evaluation and reporting

Choose a frozen checkpoint from each arm using the same real interaction budget.
Repeat this evaluation for a preregistered list of evaluation seeds. For PPO,
export the matched task's policy with `scripts/rsl_rl/play.py --export_only`
and pass its `exported/policy.pt` with `--wm_eval_ppo_policy`. This adds
that policy to the same control and trajectory-source protocol.

```bash
base=logs/iros_exp3
python scripts/velocity_wm.py play \
  --checkpoint "$base/legacy_monolithic/seed_1/last.pt" \
  --wm_eval_checkpoint "$base/physical_monolithic/seed_1/last.pt" \
  --wm_eval_checkpoint "$base/legacy_factorized/seed_1/last.pt" \
  --wm_eval_checkpoint "$base/physical_factorized/seed_1/last.pt" \
  --device cuda:0 --num_envs 128 --steps 1600 --seed 101 --viz none \
  --log_dir "$base/matched_seed1_test101"

python scripts/experiments/analyze_factorization_ablation.py \
  --root "$base" --output "$base/analysis" \
  --matched "$base/matched_seed1_test101/matched_evaluation.json"
```

Matched evaluation uses one simulated domain draw per evaluation seed, freezes
terrain curriculum, resets each policy with the same seed and timer phase,
and cycles the same commands. Every WM receives the same actions and contexts
for a given trajectory source. It uses nonoverlapping 32-step windows and
shared reset masks, and reports sample counts, nominal physical state error
and normalized reward error at horizons 1, 8, 16 and 32, by source and event
stratum. Factorized predictions resample the kick with a private RNG and the
recorded schedule context. The realized future kick is only used for scoring
and stratum membership. This makes the event-window result a non-oracle
prediction including kick variance. Training-stream audit errors are
mode-specific and may use different valid samples. Use the fresh common
no-push windows to compare pure dynamics.

Time-to-target is fixed before training at normalized collection reward 0.45,
a rolling mean over 100 consecutive iterations, and 50 consecutive threshold
passes. Report censored runs explicitly. Use the same rule for all WM arms.
Use phase-specific reporting when contrasting PPO, whose batches and
normalization have a different cadence. Optimization directions are higher
reward and lower prediction error, latency and failures. The analyzer reports
paired physical, event and interaction contrasts with sample standard deviations
and Student-t 95% intervals when at least two complete pairs exist. Time-to-target
contrasts are conditional on all four arms reaching the target. Different
terrain distributions during training and a nonzero interaction are possible.

Collection and iteration timings reuse existing synchronization boundaries.
Opt-in substage CUDA event timings reuse the end-of-iteration sync. Eager
optimizer timing includes clipping and the step. WM timing includes its
scheduled validation. Whole CUDA graph policy replays provide aggregate
iteration and WM update timing, but the profiler leaves individual policy
substages blank for graph capture. Tail averages describe steady execution;
elapsed training time includes collection warmup and first-use compilation.
Peak CUDA allocation refers to the learner process. Experiment launch uses
the existing Rough task default with whole-update CUDA Graph disabled.

## Compatibility

Old checkpoints imply factorized events, enabled pushes, historical statistics
and the pre-existing input/transition fallback. Resume and Flat-to-Rough
initialization reject mode/normalization/push-policy mismatches. Runtime
diagnostics can be enabled independently. The event switch is scoped to
Velocity-WM tasks with the associated lifecycle. This change does not register
new humanoid tasks or alter their dynamics.

## Implementation map

Python package paths below are relative to
`source/basic_loco_lib/basic_loco_lib`.

| File | Change |
|---|---|
| `scripts/velocity_wm.py` | Resolves options before environment creation and launches frozen matched evaluation. |
| `algo/surpermimic/task_lifecycle.py` and `envs/basic/surpermimic/lifecycle.py` | Routes effective mode into the environment and validates resumed and transferred configurations. |
| `envs/basic/surpermimic/agent_cfg.py` | Keeps old defaults and exposes event, normalization and diagnostics options. |
| `envs/basic/surpermimic/envs/velocity_env.py` and `diff/events.py` | Select pre/post-event successors and respect terminal/reset ordering. |
| `algo/surpermimic/learner.py` | Handles valid-only normalizers and reuses existing outer timing boundaries. |
| `envs/basic/surpermimic/agents/learner.py` and `agents/experiment_stats.py` | Dispatch imagination, verify compatibility and instrument train/held-out paths. |
| `envs/basic/surpermimic/diff/rollout_audit.py` and `diff/matched_evaluation.py` | Add stratified diagnostics and matched-action prediction and frozen-policy evaluation. |
| `envs/basic/simulation/gym_history.py` | Allows seeded resets without carrying observation history between evaluation policies. |
| `tasks/titatit/__init__.py` | Registers matched PPO with the OfficialPD + Filter Rough/Warp environment factory. |
| `scripts/experiments/` | Launches seed-paired arms and summarizes time, control, sample efficiency, prediction and factorial contrasts. |
| `tests/test_titatit_wm_events.py` | Covers event order, both Jacobians, four-group eager/compile and backward, matched masks, normalizers and checkpoint defaults. |
