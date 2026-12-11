# IROS Physical Input diagnostics

This evaluation uses the four Experiment 3 seed 1 final checkpoints. A is legacy monolithic, B physical monolithic, C legacy factorized, and D physical factorized.

```bash
PYTHON=/path/to/isaaclab/python bash scripts/experiments/iros_physical_diagnostics.sh
```

The defaults use Titatit OfficialPD Filter Rough Warp, CUDA, 128 environments, 1,600 steps per policy, and evaluation seed 101. Set `LOG_ROOT` for a different checkpoint root. Set `OUTPUT` to a fresh directory. A smoke test can use `NUM_ENVS=8 STEPS=64 DIAGNOSTIC_SAMPLES=1 OUTPUT=logs/iros_physical_diagnostics/smoke`. To repeat plots and tables without a simulator, run `python scripts/experiments/summarize_physical_diagnostics.py <output-directory>`.

Each frozen policy supplies one common set of actions and observed transitions. Commands cycle every 100 steps through forward, backward, left, right, positive yaw, negative yaw, and combined. Natural push scheduling and push bounds are retained. Terrain progression is frozen and actual importer level and column IDs are saved. The WM is initialized once per nonoverlapping 32-step window. Subsequent model inputs contain predicted state, recorded actions and pre-step controller/domain context. Targets are used only for scoring. A terminal successor can be scored, and a rollout that crosses reset cannot. Any remaining segment shorter than 32 steps is counted separately. The report stores masks independently of the model. One source is held on CPU at a time, with batched WM scoring controlled by `DIAGNOSTIC_BATCH`.

The window archives preserve source, environment, starting step and horizon-specific validity, push membership, terminal status, command, delay and terrain labels. Actual conditions that change within the horizon are tagged mixed. Error tables include per-window group RMSE in physical units, SO(3) geodesic error, wrapped wheel angle RMSE and each group's additive contribution to the unchanged weighted squared error. Finite samples determine quantiles and means, and every table retains the full denominator and explicit nonfinite count.

Equivalence probes resolve both actions through the production controller helper. The empirical test substitutes coordinates from same-delay observed donors and checks that the applied action is unchanged. Hybrid context support at the fixed physical state is unverified. The stress test deliberately uses out-of-distribution values. A second parity check compares the same resolver with the simulator's applied queue buffer on every nonterminal transition, undoing the separate assembly correction. No-op substitutions are counted separately.

The gradient files contain full state-by-action Jacobians. Orientation derivatives use the tangent at the nominal rotation. One-step probes separate raw clipping, queue filtering and application from the learned input channel. The learned channel represents applied action in Physical and newly queued action in Legacy. Multi-step probes reuse the imagination context update and hold subsequent recorded raw actions fixed. This exposes propagation through both the previous raw action filter and the queue. Probes use no-push, nonterminal, constant-delay initial windows. Jacobian norms combine coordinates with different physical units, so the per-state-group values are also provided.

The repository's simulator action-response validator uses reset and prefix replay and declares that solver-internal state is not restored. The diagnostic therefore does not generate a simulator gradient comparison. A qualified finite-difference reference requires restoring the solver and contact state, the controller and actuator states, domain randomization, event timers, and RNG, then validating repeatability before any perturbations. Push-window errors use fresh random magnitudes for factorized models and are reported separately.

All comparisons are single-seed mechanism observations.
