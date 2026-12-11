# IROS Physical Input mechanism diagnosis

Single training seed. Evaluation seed 101, 8 environments × 64 steps per source.

Shared valid windows. A terminal endpoint is included, and windows traversing reset are excluded. Delay, actual command and terrain changes are marked as mixed. Terrain type is the simulator terrain column ID.

| Model | H1 no-push mean | H8 | H16 | H32 | H32 valid / nonfinite | H32 push mean / count |
|---|---:|---:|---:|---:|---:|---:|
| A | 4.28665 | 62.1516 | 110.322 | 210.384 | 63 / 0 | — / 0 |
| B | 0.109422 | 1.12064 | 3.03736 | 13.3481 | 63 / 0 | — / 0 |
| C | 4.2811 | 52.7704 | 97.9987 | 200.629 | 63 / 0 | — / 0 |
| D | 0.179443 | 0.921092 | 3.69299 | 13.9053 | 63 / 0 | — / 0 |

Quantiles and means are finite-only. The denominator and nonfinite count are retained for every metric.
Standard RMSE is computed over coordinates within each window endpoint; orientation uses SO(3) geodesic angle.
Weighted contributions sum to the unchanged legacy weighted squared error.
Push windows include independently sampled kick magnitude for factorized models.

## Controller and model gradients

Simulator versus applied-action resolver max-coordinate error has mean 1.31031e-07 over 2047 non-terminal simulator steps.

| Model | Delay>0 immediate raw Jacobian norm, max cell mean | H8 initial-action Jacobian norm, min–max cell mean |
|---|---:|---:|
| A | 1.95275 | 0.662341–1.33084 |
| B | 0 | 1.05409–2.768 |
| C | 2.36185 | 0.597347–0.810499 |
| D | 0 | 1.0776–3.73431 |

## Action-equivalent interventions

The table shows the largest cell mean over changed interventions with a verified applied action.

| Model | Empirical inactive action | Empirical task context | OOD inactive action | OOD task context |
|---|---:|---:|---:|---:|
| A | 0.584113 | 0.115376 | 2.96491 | 2.42108 |
| B | 0 | 0 | 0 | 0 |
| C | 0.519948 | 0.222488 | 2.7386 | 3.60745 |
| D | 0 | 0 | 0 | 0 |

Empirical interventions substitute observed coordinates from the same-delay donor pool. Conditional support of the hybrid state/history is unverified. Changed and failed-equivalence counts are retained.

Unavailable: no qualified full Warp solver/controller/event/RNG restoration.
The existing action-response validation uses reset and prefix replay. It declares that solver-internal state is not restored, so it does not qualify for the full-state finite-difference comparison.
No simulator Jacobian or similarity plot is produced.

These are single-seed mechanism results. No significance inference is performed.
