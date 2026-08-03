# BikeLab GNSS/IMU Fusion Test

This folder validates an offline GNSS/IMU fusion workflow on one recorded test
segment. It is not a pipeline for processing or evaluating the full BikeLab
dataset.

The repository contains:

- ROS 2 replay, fusion, and evaluation code;
- an inventory of the local GNSS bag and IMU CSV;
- one fixed-commit validation run and its generated results.

This README covers only the repository layout and commands.

## Layout

```text
gps_fusion/
├── data/          input inventory; raw files are local and ignored by Git
├── scripts/       wrappers and the ROS 2 workspace
├── results/       recorded validation outputs and local-run destination
├── environment/   dependency versions
├── release/       checksum snapshots from earlier commits
└── archive/       private local files; never committed
```

## Test Inputs

| Input | Local path |
|---|---|
| GNSS ROS 2 bag | `data/raw/gnss/rosbag2_2026_05_26-17_05_37/` |
| IMU/AHRS CSV | `data/raw/imu/imu_20260526_170222.csv` |

The main GNSS inputs are `/fix` and `/ubx_nav_vel_ned`. RTK state and `hAcc`
come from `/ubx_nav_pvt` and `/ubx_nav_hp_pos_llh`; these quality topics are
recorded for evaluation but are not fused.

GNSS course is read from `UBXNavVelNED.heading`, converted to ROS ENU yaw, and
accepted when speed is at least `2 m/s` and course accuracy is at most `30°`.

## Four-Way Test

| Group | Output | Inputs |
|---|---|---|
| G1 | `/odometry/gps_common` | common map-frame GPS position; no yaw |
| G2 | `/compare/g02_gps_course` | GPS position + GNSS course |
| G3 | `/compare/g03_gps_course_raw_gyro` | G2 + raw `gyro_z` |
| G4 | `/compare/g04_gps_course_ahrs_rate` | G2 + AHRS `headingspeed` |

G1 is derived from:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

It is not the raw `/fix` topic and it has no observable yaw. Groups 2--4 share
the same position, course, gate, and coordinate frame. G3 and G4 differ only in
yaw-rate source.

## Build

Required environment: Ubuntu 22.04, ROS 2 Humble, Python 3.10,
`robot_localization`, `rosbag2`, and `python3-cairo`.

```bash
bash scripts/build_ros2_workspace.sh
```

The offline YAML files explicitly store the `robot_localization` 3.5.4 process
noise and initial covariance matrices. The single-fusion launch defaults to
`yaw_rate_source:=raw_gyro_z`; AHRS absolute heading is diagnostic only.

## Run

Choose a new output path:

```bash
bash scripts/run_four_way_comparison.sh \
  results/local_runs/validation_r01
```

The wrapper refuses an existing output. For a clean recorded run it also
requires the `gps_fusion` Git scope to be clean and writes:

```text
validation_r01.provenance.start.json
validation_r01.provenance.json
validation_r01.run.log
```

Evaluate and generate plots/checksums in another new directory:

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/validation_r01 \
  results/local_runs/validation_r01_analysis
```

Lower-level commands are listed in [scripts/README.md](scripts/README.md).

## Recorded Validation Run

The fixed-commit run is stored at
[`results/four_way_comparison/paper_20260803_3268094/`](results/four_way_comparison/paper_20260803_3268094/RUN_NOTES.md).
The directory name is retained for compatibility; it represents one test
segment, not a dataset-wide paper result.

The run used source commit
`3268094bc1dab400ecfaabb0886cd2960f00637a`, `start_offset=300 s`, and 1x
playback. Generated JSON, CSV, SVG, and PNG files are under `analysis/`.

These results measure internal consistency. `/fix`, GNSS course, and RTK status
come from the same receiver, so they are not independent position or body-yaw
ground truth.

## Data Safety

Raw data, result bags, logs, and `archive/` are ignored by Git. Do not overwrite
them. Verify retained inputs and historical bags with:

```bash
sha256sum --check CHECKSUMS.sha256
```

Code is MIT licensed. Recorded data are not licensed for redistribution; see
[DATA_LICENSE.md](DATA_LICENSE.md).
