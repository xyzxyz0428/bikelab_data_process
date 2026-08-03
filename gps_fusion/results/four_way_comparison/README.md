# Four-Way Comparison

The comparison branches are:

1. common GPS-position input baseline with no observable yaw;
2. GPS position plus GNSS course;
3. GPS position plus GNSS course plus raw `gyro_z`;
4. GPS position plus GNSS course plus AHRS `headingspeed`.

All downstream branches use a common GNSS-position stream. Groups 2--4 use the
same course measurements, start gate, filter configuration, and coordinate
frames. Groups 3 and 4 differ only in yaw-rate source.

## Primary Fixed-Commit Paper Run

Use [`paper_20260803_3268094/`](paper_20260803_3268094/RUN_NOTES.md) as the
primary reproducible result. It was generated at 1x playback from:

```text
3268094bc1dab400ecfaabb0886cd2960f00637a
```

Provenance reports completed status, exit code 0, a clean/stable
`gps_fusion` scope, and no integrity errors. The common comparison interval is
1217.634 s.

G1 is explicitly:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

It is not raw `/fix` and not a position-only EKF. The upstream common map
transform uses GNSS course and velocity, so G1 is a common GPS-position input
baseline rather than an end-to-end pure-GPS estimator.

| Group | Messages | Effective rate | Median/P95 moving yaw discrepancy |
|---|---:|---:|---:|
| G1 | 3,918 | 3.2169 Hz | N/A |
| G2 | 5,250 | 4.3099 Hz | 0.8125° / 4.0838° |
| G3 | 24,135 | 19.8133 Hz | 0.9250° / 4.1227° |
| G4 | 24,136 | 19.8141 Hz | 0.9181° / 4.1168° |

The original bag is RTK fixed for 7,402/9,074 PVT epochs (81.57%); the longest
float interval is 67.61 s. In the common interval, 4,161/5,760 matched quality
epochs are fixed (72.24%), 3,267 are fixed with `hAcc <= 0.1 m`, and 3,000 are
stable high-quality fixed for at least 5 s.

RTK is a same-receiver quality pseudo-reference, not independent truth. The
same receiver supplies `/fix`, course, carrier state, and `hAcc`; the latter is
an uncertainty estimate rather than measured error. All reported position and
yaw discrepancies are diagnostic internal-consistency metrics.

## Retained Lineage

- `full_run/` is the historical full result. Its exact generating commit was
  not preserved, and its bag contains an obsolete isolated position-only EKF.
  Use `full_run/four_way_evaluation_v3.json` only for historical lineage.
- `final_smoke/` is the retained 91.9-second cleaned-topology smoke test. It
  remains useful for development history but is not the paper performance
  result.

Neither retained directory was modified when the fixed-commit paper result was
added.
