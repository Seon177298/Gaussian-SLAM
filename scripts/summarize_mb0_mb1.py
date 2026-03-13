#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def summarize_run(run_dir: Path) -> dict:
    pair_rows = read_jsonl(run_dir / "analysis" / "pair_metrics.jsonl")
    correction_rows = read_jsonl(run_dir / "analysis" / "correction_metrics.jsonl")
    accepted_pairs = [row for row in pair_rows if row.get("accepted")]
    gt_trans = [row.get("gt_relative_translation_error") for row in accepted_pairs if row.get("gt_relative_translation_error") is not None]
    gt_rot = [row.get("gt_relative_rotation_error_deg") for row in accepted_pairs if row.get("gt_relative_rotation_error_deg") is not None]
    legacy_flips = [
        row for row in accepted_pairs
        if row.get("decision", {}).get("legacy_accepted") is False
    ]

    raw_ate = None
    raw_ate_path = run_dir / "ate_aligned.json"
    if raw_ate_path.exists():
        raw_ate = json.loads(raw_ate_path.read_text(encoding="utf-8")).get("rmse")

    applied_dir = run_dir / "global_consistency" / "applied"
    applied_results = {}
    if applied_dir.exists():
        for policy_dir in applied_dir.iterdir():
            if not policy_dir.is_dir():
                continue
            ate_path = policy_dir / "ate_aligned.json"
            if ate_path.exists():
                applied_results[policy_dir.name] = json.loads(ate_path.read_text(encoding="utf-8")).get("rmse")

    return {
        "run_dir": str(run_dir),
        "accepted_count": len(accepted_pairs),
        "correction_count": len(correction_rows),
        "legacy_accepted_flip_count": len(legacy_flips),
        "accepted_gt_relative_translation_error_mean": mean(gt_trans) if gt_trans else None,
        "accepted_gt_relative_rotation_error_mean": mean(gt_rot) if gt_rot else None,
        "raw_ate_aligned_rmse": raw_ate,
        "applied_ate_aligned_rmse": applied_results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Summarize M-B0 vs M-B1 outputs")
    parser.add_argument("run_dirs", nargs="+", help="Run directories to summarize")
    args = parser.parse_args()
    summaries = [summarize_run(Path(run_dir).resolve()) for run_dir in args.run_dirs]
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
