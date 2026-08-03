# BikeLab GNSS/IMU Fusion Processing

This repository-style folder contains the code, input-data inventory, and
derived results used to study GNSS/IMU fusion for the BikeLab dataset.

The directory was reorganized on 2026-07-24 from a copied system `/tmp`
snapshot. No raw-data or result-file contents were modified. Unrelated
temporary files were retained locally under `archive/` and are excluded from
Git.

## Repository Layout

```text
gps_fusion/
├── README.md
├── data/
│   ├── MANIFEST.csv
│   ├── manifests/
│   └── raw/
│       ├── gnss/
│       └── imu/
├── scripts/
│   ├── build_ros2_workspace.sh
│   ├── run_four_way_comparison.sh
│   ├── evaluate_four_way_comparison.sh
│   └── ros2_ws/src/bikelab_process/
├── results/
│   ├── MANIFEST.csv
│   ├── four_way_comparison/
│   ├── heading_validation/
│   ├── input_validation/
│   ├── single_fusion/
│   └── local_runs/
├── docs/
│   ├── DEVELOPMENT_NOTE_ZH.md
│   ├── GNSS_COURSE_METHOD.md
│   └── PAPER_RELEASE_CHECKLIST.md
├── environment/
└── archive/
```

## Detailed Development Notes

- [Chinese end-to-end fusion development note](docs/DEVELOPMENT_NOTE_ZH.md)
- [GNSS course method](docs/GNSS_COURSE_METHOD.md)
- [Paper-release checklist](docs/PAPER_RELEASE_CHECKLIST.md)

## What Is GNSS Course?

GNSS course, or course over ground, is the horizontal direction of the GNSS
velocity vector. It answers:

> In which direction is the receiver currently moving over the ground?

It is not a bearing to a destination, and it is not an independent measurement
of the bicycle body's yaw. Course and body yaw are usually close during normal
forward cycling, but can differ during sideslip, sharp turns, or when the
bicycle is being pushed sideways. Course also becomes poorly observable at low
speed.

### Raw ROS Input

The fusion pipeline reads:

```text
Topic: /ubx_nav_vel_ned
Type:  ublox_ubx_msgs/msg/UBXNavVelNED
```

The converter uses exactly these fields:

| Field | Unit | Use |
|---|---|---|
| `header.stamp` | ROS time | Preserved as the measurement timestamp |
| `g_speed` | cm/s | Reject course below the minimum horizontal speed |
| `heading` | degrees × 1e-5 | u-blox two-dimensional heading of motion |
| `c_acc` | degrees × 1e-5 | Reject course with poor accuracy and set yaw covariance |

The production converter does not recompute course from `vel_n` and `vel_e`;
it uses the u-blox `heading` field. The equivalent ENU direction can be checked
independently as `atan2(vel_n, vel_e)`.

### Conversion to ROS ENU Yaw

u-blox heading is clockwise from North. ROS ENU yaw is counter-clockwise from
East:

```text
speed_mps   = g_speed × 0.01
c_acc_deg   = c_acc × 1e-5
heading_rad = radians(heading × 1e-5)
yaw_enu     = wrap_to_pi(pi/2 - heading_rad)
```

Samples are accepted only when:

```text
speed_mps >= 2.0
c_acc_deg <= 30.0
```

The accepted measurement is published as a yaw-only
`sensor_msgs/msg/Imu` message:

```text
Topic: /gnss/course_imu
Frame: base_link
q = [0, 0, sin(yaw_enu/2), cos(yaw_enu/2)]
yaw_variance = max(radians(c_acc_deg)^2, 0.03)
```

Roll, pitch, angular velocity, and linear acceleration are marked unavailable.
The EKF configuration selects only the sixth state, absolute yaw, with
`differential: false` and `relative: false`.

Key implementation files:

- `scripts/ros2_ws/src/bikelab_process/bikelab_process/gnss_course_to_imu.py`
- `scripts/ros2_ws/src/bikelab_process/bikelab_process/fix_after_course_gate.py`
- `scripts/ros2_ws/src/bikelab_process/config/offline_four_way_compare.yaml`
- `scripts/ros2_ws/src/bikelab_process/launch/offline_four_way_compare.launch.py`

## Input Data

The original processing run used:

| Input | Repository-relative path | Size |
|---|---|---:|
| GNSS ROS 2 bag | `data/raw/gnss/rosbag2_2026_05_26-17_05_37/` | 68,955,747 bytes |
| IMU/AHRS CSV | `data/raw/imu/imu_20260526_170222.csv` | 28,984,902 bytes |

The complete raw bag contains 8,702 `/ubx_nav_vel_ned` messages and 8,796
`/fix` messages over approximately 1,541.94 seconds. The IMU and bag overlap
for approximately 1,541.83 seconds.

Raw files are copied here for local reproducibility but ignored by Git by
default. Their SHA-256 hashes are recorded in `data/MANIFEST.csv`. Do not edit
these files in place.

Verify all retained raw and primary processed artifacts with:

```bash
sha256sum --check CHECKSUMS.sha256
```

## Verified Course Processing

In the historical full four-way result:

- 5,918 `/ubx_nav_vel_ned` messages were replayed.
- 4,725 passed `speed >= 2 m/s` and `c_acc <= 30°`.
- Exactly 4,725 `/gnss/course_imu` messages were published.
- Input and output timestamps match one-to-one.
- Recomputed yaw differs by at most `2.22e-16 rad`.
- Recomputed yaw covariance differs by `0`.

This validates the course conversion and gating logic for the archived result.

## Build

Requirements:

- Ubuntu 22.04
- ROS 2 Humble
- `robot_localization`
- `rosbag2`
- `tf2_ros`
- `ublox_ubx_msgs` 0.7.4
- Python 3.10

The required `ublox_ubx_msgs` message definitions are included under
`scripts/ros2_ws/src/ublox_ubx_msgs/` with their Apache-2.0 license.

Build the copied ROS 2 package:

```bash
bash scripts/build_ros2_workspace.sh
```

## Run the Four-Way Comparison

The wrapper uses repository-relative raw-data paths and creates a new output
under `results/local_runs/`:

```bash
bash scripts/run_four_way_comparison.sh
```

An explicit output directory can be supplied:

```bash
bash scripts/run_four_way_comparison.sh \
  results/local_runs/four_way_20260724_r01
```

The output directory must not already exist.

Evaluate a new result:

```bash
bash scripts/evaluate_four_way_comparison.sh \
  results/local_runs/four_way_20260724_r01 \
  results/local_runs/four_way_20260724_r01_evaluation.json
```

## Four-Way Result Summary

The historical full replay used `start_offset=300 s`, real-time playback, and
one common GNSS input for all downstream comparison groups.

| Group | Recorded output rate | Median/P95 yaw disagreement with fix-derived course |
|---|---:|---:|
| GPS position baseline | 3.421 Hz | N/A |
| GPS + GNSS course | 4.348 Hz | 0.817° / 4.062° |
| GPS + course + raw `gyro_z` | 19.757 Hz | 0.867° / 4.145° |
| GPS + course + AHRS `headingspeed` | 19.777 Hz | 0.877° / 4.158° |

These are internal consistency metrics, not independent positioning ground
truth. `/fix` participates in the processing, and course comes from the same
GNSS receiver.

The authoritative archived report is:

```text
results/four_way_comparison/full_run/four_way_evaluation_v3.json
```

### Historical Artifact Caveat

The archived full-run bag was created before an invalid, isolated
position-only EKF was removed from the launch file. The current evaluator uses
`/odometry/gps_common` as the position-only baseline and correctly marks its
yaw as unobservable. The obsolete node did not publish TF or feed the other
groups.

The original build used symlinks to a mutable working tree and no exact source
commit was preserved. Therefore the archived bag is a valid historical result,
but it is not bit-for-bit reproducible from the current source snapshot. For a
paper release, run a new full real-time experiment from a fixed Git commit and
record the commit, environment, command, and output hashes.

## Publication and Privacy

- The raw bag contains exact WGS84 positions and a complete route.
- It also contains `/rosout`, RTCM/NTRIP-related topics, and parameter data.
- Review route privacy, consent, and correction-data redistribution rights
  before public release.
- Files larger than GitHub's normal limits are ignored. Publish them through a
  DOI repository such as Zenodo/OSF, or install Git LFS and update the policy.
- The code package declares MIT, but this folder does not yet contain a
  repository-level license. The data license must be selected separately.
- Add `LICENSE`, a data license, and `CITATION.cff` only after the authors,
  ownership, redistribution terms, and DOI have been confirmed.
