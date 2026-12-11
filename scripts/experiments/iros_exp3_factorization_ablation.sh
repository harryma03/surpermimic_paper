#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."

read -r -a seeds <<< "${SEEDS:-1 2 3}"
python_bin="${PYTHON:-python}"
root="${LOG_ROOT:-logs/iros_exp3}"
task=Titatit-OfficialPD-Filter-Velocity-Rough-WM-Warp
groups=(legacy_monolithic physical_monolithic legacy_factorized physical_factorized)
if [[ -n ${GROUP:-} ]]; then
    case "$GROUP" in
        legacy_monolithic|physical_monolithic|legacy_factorized|physical_factorized) groups=("$GROUP");;
        *) printf 'Unknown group %s\n' "$GROUP" >&2; exit 2;;
    esac
fi

for seed in "${seeds[@]}"; do
    for group in "${groups[@]}"; do
        log_dir="$root/$group/seed_$seed"
        if [[ -e "$log_dir" ]]; then
            printf 'Run directory already exists: %s\n' "$log_dir" >&2
            exit 2
        fi
        cmd=("$python_bin" scripts/velocity_wm.py train --task "$task"
             --device "${DEVICE:-cuda:0}" --num_envs "${NUM_ENVS:-4096}"
             --iterations "${ITERATIONS:-10000}" --seed "$seed" --viz none
             --wm_input_mode "${group%_*}" --wm_event_mode "${group#*_}"
             --wm_transition_mode full_state_increment --wm_geometry_mode none
             --wm_norm_samples valid --wm_experiment_metrics --log_dir "$log_dir")
        if [[ ${DRY_RUN:-0} == 1 ]]; then
            printf '%q ' "${cmd[@]}"
            printf '\n'
        else
            "${cmd[@]}"
        fi
    done
done
