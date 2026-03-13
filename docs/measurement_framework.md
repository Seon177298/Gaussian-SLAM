# Measurement Framework

This framework is designed for system-level analysis of geometry inconsistency and loop closure in RGB-D static indoor scenes.

## Signal Taxonomy

The signals are organized along the causal chain:

1. `observation`
   - raw input quality and scene observability
   - examples: valid depth ratio, zero-depth ratio, RGB brightness, RGB gradient, depth-boundary strength
2. `tracking`
   - pose initialization, optimization outcome, and frame-to-map consistency
   - examples: init/final pose error, tracking-mask coverage, alpha coverage, odometer fallback, optimization time
3. `mapping`
   - how new geometry is seeded, filtered, and refined
   - examples: sampled candidate points, points added, points filtered out, prune counts, keyframe window size, residuals
4. `submap`
   - local map lifecycle and aggregate geometry state
   - examples: trigger reason, pose span, GT pose span, anchor-to-GT error, AABB volume, centroid, Gaussian density
5. `pair`
   - candidate scoring and inter-submap compatibility
   - examples: overlap ratio, anchor distance, score, fitness, RMSE, pre-ICP centroid distance, correspondence count, GT-relative pair pose error
6. `correction`
   - accepted loop/correction actions and their size
   - examples: transform magnitude, affected keyframes, policy, mode, applied flag

## Storage Schema

All measurements are stored under `analysis/` with schema version `stage2_v1`.

- `run_manifest.json`
- `observation_metrics.jsonl`
- `frame_metrics.jsonl`
- `keyframe_metrics.jsonl`
- `submap_metrics.jsonl`
- `pair_metrics.jsonl`
- `correction_metrics.jsonl`

Each record carries a common envelope:

- `schema_version`
- `run_id`
- `scene_name`
- `sequence_id`
- `dataset_name`
- `config_hash`
- `timestamp`
- `module`
- `event_index`

Each payload may additionally use the grouped blocks below:

- `timing`
- `counts`
- `quality`
- `decision`
- `pose`
- `residuals`

## Analysis Questions

1. Observation -> Tracking
   - Do poor depth coverage and weak texture predict unstable tracking?
2. Tracking -> Mapping
   - Do biased or expensive tracking updates produce larger geometry residuals or more aggressive growth?
3. Mapping -> Submap
   - Which submap policies create redundant or unstable local geometry?
4. Submap -> Pair
   - Which submap properties produce ambiguous loop candidates?
5. Pair -> Correction
   - Which candidate properties lead to stable versus ambiguous corrections?
6. End-to-end
   - Which early signals best predict later loop ambiguity or large correction magnitudes?

## Plot And Statistical Test Plan

- Observation quality vs tracking stability
  - plots: scatter, ECDF, box plots
  - tests: Spearman correlation, Mann-Whitney U
- Tracking improvement from initialization to final pose
  - plots: paired line plots, violin plots
  - tests: Wilcoxon signed-rank
- Mapping efficiency and geometry growth
  - plots: stacked bars and time series for sampled/add/pruned counts
  - tests: Spearman correlation, bootstrap confidence intervals
- Submap health and boundary policy
  - plots: run-order trend charts for Gaussian count, AABB volume, density, pose span
  - tests: bootstrap median intervals, Mann-Whitney U across configs
- Pair and correction quality
  - plots: accepted vs rejected score distributions, anchor distance vs score, correction magnitude histograms
  - tests: Mann-Whitney U, Spearman correlation, acceptance-rate comparisons across settings

## Intended Paper Claim Support

The framework is built to support propagation claims of the form:

`observation quality -> tracking bias -> geometry inconsistency -> submap ambiguity -> loop candidate ambiguity -> correction instability`

The goal is not only to show that inconsistency exists, but to show where it forms and how it propagates into global-consistency failure.

GT-anchored labels are included so the analysis can distinguish direct inconsistency measurements from weaker proxies.
