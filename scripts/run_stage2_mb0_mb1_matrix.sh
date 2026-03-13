#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ada6k4_01/project/slam/research_repos/Gaussian-SLAM"
PYTHON_BIN="/home/ada6k4_01/project/slam/venv_slam/bin/python"
export PYTHONPATH="$ROOT"
export DISABLE_WANDB=true
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
RUNNER="$ROOT/scripts/run_slam_trajonly.py"

SEEDS=(7 17 27)
RUNS=(
  "motion_overlap_legacy $ROOT/configs/TUM_RGBD/stage2_freiburg3_walking_halfsphere_motion_overlap_legacy.yaml motion_overlap_legacy"
  "reliability_v1 $ROOT/configs/TUM_RGBD/stage2_freiburg3_walking_halfsphere_reliability_v1.yaml reliability_v1"
)

for entry in "${RUNS[@]}"; do
  read -r run_name config_path policy <<<"$entry"
  for seed in "${SEEDS[@]}"; do
    output_path="$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere/${run_name}_seed${seed}"
    echo "[$(date '+%F %T')] START ${run_name} seed=${seed} gpu=${CUDA_VISIBLE_DEVICES}"
    "$PYTHON_BIN" "$RUNNER" "$config_path" --seed "$seed" --output_path "$output_path"
    echo "[$(date '+%F %T')] APPLY ${run_name} seed=${seed} policy=${policy}"
    applied_path="$output_path/global_consistency/applied/${policy}"
    "$PYTHON_BIN" "$ROOT/run_apply_global_consistency.py" --checkpoint_path "$output_path" --policy "$policy" --output_path "$applied_path"
    echo "[$(date '+%F %T')] EVAL_APPLIED ${run_name} seed=${seed}"
    "$PYTHON_BIN" "$ROOT/scripts/evaluate_applied_trajectory.py" "$applied_path"
    echo "[$(date '+%F %T')] DONE ${run_name} seed=${seed}"
  done
done
