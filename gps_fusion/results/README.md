# Results

This directory separates paper-relevant results from the retained local
temporary-file archive.

## `four_way_comparison/full_run`

Historical full real-time replay, approximately 1240.96 seconds:

- `four_way_evaluation_v3.json` is the authoritative evaluation.
- Superseded evaluator reports are retained privately under
  `archive/evaluator_lineage/` and are not part of the publishable result.
- `result/metadata.yaml` is suitable for Git.
- `result/result_0.db3` is retained locally but ignored because it exceeds the
  normal GitHub single-file limit.

The bag contains an obsolete, isolated `/compare/g01_gps_position` output.
Current evaluation does not use it. See the root README for the reproducibility
caveat.

The current G1 baseline is `/odometry/gps_common`, produced by:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

It is therefore a common GPS-position input baseline, not raw `/fix`, not a
position-only EKF, and not an end-to-end pure-GPS estimator. Its yaw is
unobservable. The upstream common transform uses GNSS course and velocity.

## `four_way_comparison/final_smoke`

A 91.9-second validation of the cleaned launch topology. It is a smoke test,
not a paper performance result.

## `single_fusion/historical_course_gated_10x`

Historical accelerated diagnostic run. Its metrics are internal validation
only; 10x playback output rate is not a production performance measurement.

## `heading_validation`

Two archived comparisons of AHRS absolute heading against:

- u-blox VELNED course; and
- course derived from local ENU position differences.

These are derived result CSV files, not raw sensor data.

## `input_validation`

The original preflight JSON. It preserves absolute paths from the machine that
generated it and is retained unchanged for provenance.

## `local_runs`

Destination for newly reproduced runs. No new full paper run is claimed by
this document yet. The next full 1x comparison must be generated from the
final clean experiment commit, not inferred from the historical archive or
the 91.9-second smoke test.

`scripts/run_four_way_comparison.sh` requires a unique output and automatically
writes these sidecars:

```text
<run>.provenance.start.json
<run>.provenance.json
<run>.run.log
```

The final provenance JSON records:

- input hashes;
- Git commit;
- `gps_fusion` scoped clean state;
- exact command;
- complete effective YAML content and hash;
- OS, ROS, Python, RMW/DDS versions;
- playback rate and start offset;
- output hashes and topic counts;
- timestamps, exit status, run-log hash, and integrity errors.

The current launch files also replay and record `/ubx_nav_pvt` and
`/ubx_nav_hp_pos_llh` in future outputs. These are audit-only receiver-quality
topics and are not fused. They preserve fixed/float state and
receiver-estimated `hAcc` for audit; the current stratified evaluator reads the
original GNSS bag as its authoritative complete quality source.

## Quality-Stratified Evaluation

`rtk_quality_evaluate` writes a non-overwriting JSON report and optional epoch
CSV for four predeclared strata:

| Stratum | Rule |
|---|---|
| `all` | every matched sample |
| `fixed` | PVT carrier state is RTK fixed |
| `fixed_hacc` | fixed and HPPOSLLH `hAcc <= 0.1 m` |
| `stable_fixed` | `fixed_hacc` after at least 5 s continuous fixed residence |

A gap greater than 1 s splits a carrier-state run by default. `hAcc` is the
receiver's uncertainty estimate, not measured error. Because `/fix`, PVT, and
HPPOSLLH come from the same receiver, even stable RTK fixed is a high-quality
pseudo-reference rather than independent ground truth. The dataset has no
dual-antenna heading observations.

Expected files for the next formal run are:

```text
<run>_evaluation.json
<run>_rtk.json
<run>_rtk_timeline.csv
<run>_figures/
```

The recommended command creates the evaluation, RTK reports, publication
bundle, and release-level manifest/checksums together in a new directory:

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/four_way_paper_r01 \
  results/local_runs/four_way_paper_r01_release
```

The publication directory contains SVG/PNG trajectory and local-zoom plots,
G1–G4 translation-only position-discrepancy CDF/box plots, yaw-course
time/CDF/box plots, raw-gyro versus AHRS-rate plots, an RTK status/`hAcc` plot,
CSV source tables, captions, a summary CSV, and a generation manifest. Every
generator refuses to overwrite an existing output. The position figure data
use the evaluator's matching and per-group translation alignment.

## Release Inventories

`results/MANIFEST.csv` and the root `CHECKSUMS.sha256` describe retained
artifacts from the current archive. A paper release should additionally create
new versioned inventory/checksum files with
`scripts/generate_artifact_manifest.py` after the full run, evaluations, and
figures are complete. The selected release must exclude `archive/`, including
the approximately 724 MB `archive/copied_tmp_snapshot`, plus ROS build/install
trees, logs, and caches.

The code license and citation metadata now exist at repository level. Public
data redistribution is still prohibited by `DATA_LICENSE.md` until ownership,
consent, exact-route privacy, correction-service rights, final authors, and
the dataset license are confirmed.
