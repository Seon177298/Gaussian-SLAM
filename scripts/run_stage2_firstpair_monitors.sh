#!/usr/bin/env bash
set -euo pipefail

ROOT="/home/ada6k4_01/project/slam/research_repos/Gaussian-SLAM"
CONFIG_DIR="$ROOT/configs/TUM_RGBD"
PYTHON_BIN="/home/ada6k4_01/project/slam/venv_slam/bin/python"
export PYTHONPATH="$ROOT"
export DISABLE_WANDB=true

run_one() {
  local name="$1"
  local config_path="$2"
  printf '\n[%s] START %s\n' "$(date '+%F %T')" "$name"
  "$PYTHON_BIN" "$ROOT/run_slam.py" "$config_path"
  local status=$?
  printf '[%s] END %s exit=%s\n' "$(date '+%F %T')" "$name" "$status"
  return "$status"
}

run_one "policy_motion_firstpair" "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_policy_motion_firstpair.yaml"
run_one "radius_large_firstpair" "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_radius_large_firstpair.yaml"
run_one "candidate_temporal_firstpair" "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_candidate_temporal_firstpair.yaml"
run_one "candidate_overlap_firstpair" "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_candidate_overlap_firstpair.yaml"
