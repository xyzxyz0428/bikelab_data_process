# Fixed-Commit Four-Way Validation Run

This is a 1x replay of one test segment. The directory name is a retained legacy
path; the run does not represent the full dataset.

## Run

| Item | Value |
|---|---|
| Source commit | `3268094bc1dab400ecfaabb0886cd2960f00637a` |
| Start offset | `300.0 s` |
| Playback rate | `1.0` |
| ROS domain | `75` |
| Bag duration | `1241.905 s` |
| Common evaluated interval | `1217.634 s` |
| Status | completed; exit code 0; no integrity errors |

The command, effective configuration, dependency versions, hashes, topic
counts, and Git state are stored in
[`result.provenance.json`](result.provenance.json).

## Outputs

G1 is `/odometry/gps_common`, produced by:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

| Group | Inputs | Messages | Rate | Median/P95 yaw-course difference |
|---|---|---:|---:|---:|
| G1 | common GPS position | 3,918 | 3.2169 Hz | N/A |
| G2 | GPS + GNSS course | 5,250 | 4.3099 Hz | 0.8125° / 4.0838° |
| G3 | G2 + raw `gyro_z` | 24,135 | 19.8133 Hz | 0.9250° / 4.1227° |
| G4 | G2 + AHRS `headingspeed` | 24,136 | 19.8141 Hz | 0.9181° / 4.1168° |

## RTK Counts

| Selection | Count |
|---|---:|
| PVT epochs in the source bag | 9,074 |
| RTK fixed | 7,402 (81.57%) |
| Matched quality epochs in the common interval | 5,760 |
| RTK fixed in the common interval | 4,161 (72.24%) |
| Fixed and `hAcc <= 0.1 m` | 3,267 |
| Above plus at least 5 s continuous fixed | 3,000 |

## Files

```text
result/metadata.yaml
result.provenance.start.json
result.provenance.json
analysis/four_way_evaluation.json
analysis/rtk_quality.json
analysis/rtk_quality_timeline.csv
analysis/publication/
analysis/CHECKSUMS.sha256
```

The metrics compare outputs with observations from the same GNSS receiver.
They show internal consistency, not independent position or body-yaw accuracy.
