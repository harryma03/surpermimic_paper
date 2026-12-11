# IROS Physical Input mechanism diagnosis

Single training seed. Evaluation seed 101, 128 environments × 1600 steps per source.

Shared valid windows. A terminal endpoint is included, and windows traversing reset are excluded. Delay, actual command and terrain changes are marked as mixed. Terrain type is the simulator terrain column ID.

| Model | H1 no-push mean | H8 | H16 | H32 | H32 valid / nonfinite | H32 push mean / count |
|---|---:|---:|---:|---:|---:|---:|
| A | 2.75454 | 58.3237 | 106.591 | 207.833 | 23945 / 0 | 199.129 / 1002 |
| B | 0.0758188 | 0.61681 | 1.80886 | 9.29657 | 23945 / 0 | 27.7793 / 1002 |
| C | 3.51754 | 47.0878 | 102.098 | 237.438 | 23945 / 0 | 171.736 / 1002 |
| D | 0.0781977 | 0.692798 | 2.25112 | 11.3446 | 23945 / 0 | 32.9315 / 1002 |

## H32 no-push weighted error by state group

Each entry is the mean additive contribution to the original loss.

| State group | A | B | C | D |
|---|---:|---:|---:|---:|
| root position | 40.1928 | 0.849977 | 86.5302 | 1.17701 |
| root orientation | 59.174 | 2.96624 | 69.1951 | 3.99536 |
| root linear velocity | 10.0599 | 0.149574 | 9.44158 | 0.174054 |
| root angular velocity | 7.37107 | 0.259967 | 7.38074 | 0.314083 |
| leg joint position | 54.1953 | 1.06208 | 33.9663 | 1.28547 |
| wheel joint position | 27.5408 | 3.78203 | 24.7409 | 4.17224 |
| leg joint velocity | 5.68213 | 0.130027 | 2.6476 | 0.134062 |
| wheel velocity | 3.61684 | 0.0966762 | 3.53598 | 0.0922908 |

Quantiles and means are finite-only. The denominator and nonfinite count are retained for every metric.
Standard RMSE is computed over coordinates within each window endpoint; orientation uses SO(3) geodesic angle.
Weighted contributions sum to the unchanged legacy weighted squared error.
Push windows include independently sampled kick magnitude for factorized models.

## Controller and model gradients

Simulator versus applied-action resolver max-coordinate error has mean 1.1277e-07 over 818533 non-terminal simulator steps.

| Model | Delay>0 immediate raw Jacobian norm, max cell mean | H8 initial-action Jacobian norm, min–max cell mean |
|---|---:|---:|
| A | 1.69512 | 0.723041–1.10633 |
| B | 0 | 0.923416–1.72412 |
| C | 1.7945 | 0.565381–0.711306 |
| D | 0 | 0.956041–1.58836 |

## Action-equivalent interventions

The table shows the largest cell mean over changed interventions with a verified applied action.

| Model | Empirical inactive action | Empirical task context | OOD inactive action | OOD task context |
|---|---:|---:|---:|---:|
| A | 0.531237 | 0.101746 | 2.69956 | 1.85147 |
| B | 0 | 0 | 0 | 0 |
| C | 0.416535 | 0.180772 | 2.28211 | 2.63795 |
| D | 0 | 0 | 0 | 0 |

Empirical interventions substitute observed coordinates from the same-delay donor pool. Conditional support of the hybrid state/history is unverified. Changed and failed-equivalence counts are retained.

Unavailable: no qualified full Warp solver/controller/event/RNG restoration.
The existing action-response validation uses reset and prefix replay. It declares that solver-internal state is not restored, so it does not qualify for the full-state finite-difference comparison.
No simulator Jacobian or similarity plot is produced.

These are single-seed mechanism results. No significance inference is performed.
