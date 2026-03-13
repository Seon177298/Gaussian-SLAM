#!/usr/bin/env bash
set -uo pipefail

ROOT="/home/ada6k4_01/project/slam/research_repos/Gaussian-SLAM"
CONFIG_DIR="$ROOT/configs/TUM_RGBD"
PYTHON_BIN="/home/ada6k4_01/project/slam/venv_slam/bin/python"
export PYTHONPATH="$ROOT"
export DISABLE_WANDB=true
MAX_RETRIES="${MAX_RETRIES:-2}"
SUMMARY_DIR="$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere"
SUMMARY_LOG="$SUMMARY_DIR/queue_summary.log"
mkdir -p "$SUMMARY_DIR"

run_one() {
  local name="$1"
  local config_path="$2"
  local output_path="$3"
  local attempt=1
  local status=1
  mkdir -p "$output_path"
  while [ "$attempt" -le "$MAX_RETRIES" ]; do
    printf '\n[%s] START %s attempt=%s\n' "$(date '+%F %T')" "$name" "$attempt" | tee -a "$SUMMARY_LOG"
    "$PYTHON_BIN" "$ROOT/run_slam.py" "$config_path" --output_path "$output_path" 2>&1 | tee "$output_path/run.log"
    status=${PIPESTATUS[0]}
    printf '[%s] END %s attempt=%s exit=%s\n' "$(date '+%F %T')" "$name" "$attempt" "$status" | tee -a "$SUMMARY_LOG"
    if [ "$status" -eq 0 ]; then
      return 0
    fi
    attempt=$((attempt + 1))
    if [ "$attempt" -le "$MAX_RETRIES" ]; then
      printf '[%s] RETRY %s next_attempt=%s\n' "$(date '+%F %T')" "$name" "$attempt" | tee -a "$SUMMARY_LOG"
      sleep 2
    fi
  done
  printf '[%s] SKIP_AFTER_FAILURE %s final_exit=%s\n' "$(date '+%F %T')" "$name" "$status" | tee -a "$SUMMARY_LOG"
  return 0
}

run_one "B0_base" \
  "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_base.yaml" \
  "$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere/base"

run_one "P1_policy_motion" \
  "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_policy_motion.yaml" \
  "$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere/policy_motion"

run_one "R1_radius_large" \
  "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_radius_large.yaml" \
  "$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere/radius_large"

run_one "C1_candidate_temporal" \
  "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_candidate_temporal.yaml" \
  "$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere/candidate_temporal"

run_one "C2_candidate_overlap" \
  "$CONFIG_DIR/stage2_freiburg3_walking_halfsphere_candidate_overlap.yaml" \
  "$ROOT/output/TUM_RGBD/stage2/f3_walking_halfsphere/candidate_overlap"
