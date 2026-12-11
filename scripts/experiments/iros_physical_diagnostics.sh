#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
python_bin="${PYTHON:-python}"
root="${LOG_ROOT:-logs/iros_exp3}"
output="${OUTPUT:-logs/iros_physical_diagnostics/seed1_eval101}"
groups=(legacy_monolithic physical_monolithic legacy_factorized physical_factorized)
args=(--checkpoint "$root/${groups[0]}/seed_1/last.pt")
for group in "${groups[@]:1}"; do
    args+=(--wm_eval_checkpoint "$root/$group/seed_1/last.pt")
done
if [[ -e "$output" ]]; then
    printf 'Output already exists: %s\n' "$output" >&2
    exit 2
fi
"$python_bin" scripts/velocity_wm.py play --physical_diagnostics "${args[@]}" \
    --task Titatit-OfficialPD-Filter-Velocity-Rough-WM-Warp --viz none \
    --device "${DEVICE:-cuda:0}" --num_envs "${NUM_ENVS:-128}" --steps "${STEPS:-1600}" \
    --seed "${EVAL_SEED:-101}" --diagnostic_batch "${DIAGNOSTIC_BATCH:-256}" \
    --diagnostic_samples "${DIAGNOSTIC_SAMPLES:-4}" --log_dir "$output"
"$python_bin" scripts/experiments/summarize_physical_diagnostics.py "$output"
