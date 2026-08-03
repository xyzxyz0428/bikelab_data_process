# Results

This directory separates paper-relevant results from the retained local
temporary-file archive.

## `four_way_comparison/paper_20260803_3268094`

Primary reproducible 1x paper result generated from fixed commit
`3268094bc1dab400ecfaabb0886cd2960f00637a`. The common evaluated interval is
1217.634 s. Final provenance reports `status=completed`, exit code 0, a clean
and capture-stable `gps_fusion` scope, and `integrity_errors=[]`.

G1 is the common GPS-position input baseline:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

It is not raw `/fix`, not a position-only EKF, and has no observable yaw. The
upstream common transform uses GNSS course and velocity, so G1 is also not an
end-to-end pure-GPS estimator.

| Group | Messages | Effective rate | Median/P95 moving yaw discrepancy |
|---|---:|---:|---:|
| G1 common GPS position | 3,918 | 3.2169 Hz | N/A |
| G2 GPS + course | 5,250 | 4.3099 Hz | 0.8125° / 4.0838° |
| G3 GPS + course + raw gyro | 24,135 | 19.8133 Hz | 0.9250° / 4.1227° |
| G4 GPS + course + AHRS rate | 24,136 | 19.8141 Hz | 0.9181° / 4.1168° |

Full-bag PVT quality contains 7,402/9,074 fixed epochs (81.57%) and a 67.61 s
longest float interval. Within the common result interval, 4,161/5,760 matched
quality epochs are fixed (72.24%), 3,267 are also `hAcc <= 0.1 m`, and 3,000
also satisfy the 5 s stable-fixed rule.

The directory contains the result bag, immutable provenance sidecars and log,
the standard/RTK evaluations, publication figures and source tables, and an
artifact manifest/checksum list. See [RUN_NOTES.md](four_way_comparison/paper_20260803_3268094/RUN_NOTES.md)
for the exact interpretation and file index.

All position and yaw values are same-receiver internal consistency diagnostics,
not independent accuracy. RTK fixed is a high-quality pseudo-reference because
the same receiver's `/fix` participates in fusion; `hAcc` is receiver-reported
uncertainty, not measured error.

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

Destination for temporary development reproductions. The completed formal run
was promoted to `four_way_comparison/paper_20260803_3268094`; future reruns
must continue to use unique paths and clean fixed commits.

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

The fixed-commit result records `/ubx_nav_pvt` and `/ubx_nav_hp_pos_llh`.
These are audit-only receiver-quality topics and are not fused. They preserve
fixed/float state and receiver-estimated `hAcc`; the stratified evaluator uses
the original GNSS bag as its authoritative complete quality source.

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

The completed fixed-commit result contains:

```text
analysis/four_way_evaluation.json
analysis/rtk_quality.json
analysis/rtk_quality_timeline.csv
analysis/publication/
analysis/artifact_manifest.csv
analysis/CHECKSUMS.sha256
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

`results/MANIFEST.csv` and the root `CHECKSUMS.sha256` describe older retained
artifacts. The fixed-commit run has its own generated
`analysis/artifact_manifest.csv` and `analysis/CHECKSUMS.sha256`; every listed
entry passed `sha256sum --check` during the documentation update. A later
public dataset release still needs an owner-approved release inventory and
must exclude `archive/`, including the approximately 724 MB
`archive/copied_tmp_snapshot`, plus ROS build/install trees, logs, and caches.

The code license and citation metadata now exist at repository level. Public
data redistribution is still prohibited by `DATA_LICENSE.md` until ownership,
consent, exact-route privacy, correction-service rights, final authors, and
the dataset license are confirmed.
