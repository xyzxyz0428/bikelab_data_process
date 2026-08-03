# Fixed-Commit Paper Four-Way Run

## Run Identity

This is the completed 1x four-way paper experiment generated from the fixed
source commit:

```text
3268094bc1dab400ecfaabb0886cd2960f00637a
```

The run used `start_offset=300.0 s`, `playback_rate=1.0`, and ROS domain 75.
The common evaluated comparison interval is 1217.634 s. The recorded bag is
longer (1241.905 s) because it also contains startup and initialization time.

The final provenance record reports:

- `status=completed` and exit code 0;
- formal-run mode enabled;
- the `gps_fusion` Git scope clean;
- Git state stable during provenance capture;
- an empty scoped status;
- `integrity_errors=[]`;
- captured command, effective YAML/launch/environment files, dependency
  versions, input/output hashes, bag information, and the complete run log.

See [result.provenance.json](result.provenance.json) for the authoritative
machine-readable record.

## What G1 Means

G1 is not the raw `/fix` message and is not a position-only EKF. Its chain is:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

`/fix` supplies WGS84 position, and `navsat_transform_node` expresses that
position in the common map frame. G1 has no observable yaw. The upstream
reference transform uses GNSS course and velocity, so G1 is correctly named
the **common GPS-position input baseline** and must not be described as an
end-to-end pure-GPS estimator.

## Four-Way Results

Yaw values are discrepancies relative to course derived from `/fix/fusion`
during motion (`speed >= 2 m/s`). They are internal same-receiver consistency
diagnostics.

| Group | Selected inputs | Messages | Effective rate | Median yaw discrepancy | P95 yaw discrepancy |
|---|---|---:|---:|---:|---:|
| G1 | Common GPS position input | 3,918 | 3.2169 Hz | N/A | N/A |
| G2 | GPS `x/y` + GNSS course yaw | 5,250 | 4.3099 Hz | 0.8125° | 4.0838° |
| G3 | G2 + raw `gyro_z` yaw rate | 24,135 | 19.8133 Hz | 0.9250° | 4.1227° |
| G4 | G2 + AHRS `headingspeed` yaw rate | 24,136 | 19.8141 Hz | 0.9181° | 4.1168° |

The standard evaluator reports `ok=true` and no validation errors. It also
retains error-level startup diagnostic messages (`No events recorded`) and a
warning that `/fix/fusion` is a fusion input rather than independent truth.
Those warnings must not be hidden when interpreting the result.

The authoritative report is
[four_way_evaluation.json](analysis/four_way_evaluation.json).

## RTK Quality Stratification

Across the complete original GNSS bag:

| Measure | Result |
|---|---:|
| PVT epochs | 9,074 |
| RTK-fixed epochs | 7,402 (81.57%) |
| Float epochs | 1,672 (18.43%) |
| Longest float interval | 67.61 s |

Within the common result interval, 5,761 reference fixes were present and
5,760 had a matched quality epoch:

| Stratum | Quality epochs |
|---|---:|
| All matched quality epochs | 5,760 |
| RTK fixed | 4,161 (72.24%) |
| Fixed and `hAcc <= 0.1 m` | 3,267 |
| Stable high-quality fixed (`>= 5 s`) | 3,000 |

RTK fixed is a **high-quality same-receiver pseudo-reference**, not independent
ground truth. The evaluated filters consume `/fix` from this GNSS receiver,
and `hAcc` is the receiver's uncertainty estimate rather than an externally
measured error. The receiver is single-antenna in this dataset; there is no
dual-antenna body-heading truth.

The authoritative quality report is
[rtk_quality.json](analysis/rtk_quality.json), with its public epoch timeline
in [rtk_quality_timeline.csv](analysis/rtk_quality_timeline.csv).

## Generated Artifacts

Post-processing generated:

- the standard and RTK-stratified evaluation reports;
- SVG/PNG full-trajectory and local-zoom figures;
- translation-only position-discrepancy CDF and box plots;
- yaw-course error time-series, CDF, and box plots;
- raw-gyro/AHRS-rate time-series, scatter, and difference plots;
- the RTK status/`hAcc` time-series;
- source CSV tables, captions, and a figure-generation manifest;
- an explicit artifact manifest and SHA-256 checksum list.

Human review of every generated PNG found no clipping, empty plots, or severe
label overlap. The automatic local zoom has limited additional information and
is retained as an auxiliary figure rather than a primary result figure.

At the time this note was written, every artifact listed in
[CHECKSUMS.sha256](analysis/CHECKSUMS.sha256) passed `sha256sum --check`. This
`RUN_NOTES.md` file was added afterward and is not itself listed in that
generated manifest.

## Interpretation Boundary

The result supports reproducibility, pipeline validity, output-rate reporting,
and internal course-consistency comparisons. It does **not** establish
independent absolute position accuracy, bicycle body-yaw accuracy, or yaw-rate
accuracy. `/fix`, GNSS course, PVT carrier state, and HPPOSLLH `hAcc` all come
from the same receiver, while raw `gyro_z` and AHRS `headingspeed` come from the
same IMU/AHRS device chain.

This run is a scientific processing artifact, not authorization for public
data redistribution. Dataset ownership, participant consent, route privacy,
RTCM/NTRIP redistribution rights, the final data license, authors, and DOI
metadata remain unresolved owner decisions.
