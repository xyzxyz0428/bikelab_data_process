# Offline Fusion Quick Guide

This package replays one GNSS bag and one IMU CSV to check the offline fusion
workflow. It is not a full-dataset processing tool.

## Build

```bash
cd /path/to/gps_fusion
bash scripts/build_ros2_workspace.sh
source /opt/ros/humble/setup.bash
source scripts/ros2_ws/install/setup.bash
```

## Input Check

```bash
ros2 run bikelab_process fusion_preflight \
  --bag data/raw/gnss/rosbag2_2026_05_26-17_05_37 \
  --imu-csv data/raw/imu/imu_20260526_170222.csv
```

## Single Fusion

```bash
ros2 launch bikelab_process offline_gps_imu_fusion.launch.py \
  bag:="$(pwd)/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  imu_file:="$(pwd)/data/raw/imu/imu_20260526_170222.csv" \
  output_bag:="$(pwd)/results/local_runs/single_r01" \
  playback_rate:=1.0
```

The default direction inputs are GNSS course and raw `gyro_z`. AHRS absolute
heading is recorded for diagnostics but is not fused.

## Four-Way Comparison

```bash
bash scripts/run_four_way_comparison.sh \
  results/local_runs/validation_r01
```

The four variants use common position/course inputs. G3 uses raw `gyro_z`; G4
uses AHRS `headingspeed`.

## Evaluate

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/validation_r01 \
  results/local_runs/validation_r01_analysis
```

All output paths must be new. The launch and wrappers refuse to overwrite an
existing bag, report, or analysis directory.

`/fix` is also a fusion input, so `/fix`-based position and course differences
are consistency checks rather than independent accuracy measurements.
