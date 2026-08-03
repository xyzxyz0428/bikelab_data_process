# BikeLab GNSS/IMU Fusion Processing

This repository-style folder contains the code, input-data inventory, and
derived results used to study GNSS/IMU fusion for the BikeLab dataset.

The directory was reorganized on 2026-07-24 from a copied system `/tmp`
snapshot. No raw-data or result-file contents were modified. Unrelated
temporary files were retained locally under `archive/` and are excluded from
Git. The first repository snapshot is fixed at Git commit `fa3237c`; the final
paper experiment must use the later clean commit that contains the completed
reproducibility tooling and must record that commit automatically.

## Repository Layout

```text
gps_fusion/
├── README.md
├── LICENSE
├── CITATION.cff
├── DATA_LICENSE.md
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
│   ├── postprocess_four_way_run.sh
│   ├── collect_run_provenance.py
│   ├── generate_publication_figures.sh
│   ├── generate_artifact_manifest.py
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
│   ├── EVALUATION_METHOD.md
│   ├── GNSS_COURSE_METHOD.md
│   ├── PAPER_RELEASE_CHECKLIST.md
│   └── RELEASE_DECISIONS_REQUIRED.md
├── environment/
├── release/
└── archive/
```

## Detailed Development Notes

- [Chinese end-to-end fusion development note](docs/DEVELOPMENT_NOTE_ZH.md)
- [Exact evaluation method and interpretation limits](docs/EVALUATION_METHOD.md)
- [GNSS course method](docs/GNSS_COURSE_METHOD.md)
- [Paper-release checklist](docs/PAPER_RELEASE_CHECKLIST.md)
- [Owner decisions required before public data release](docs/RELEASE_DECISIONS_REQUIRED.md)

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
- `python3-cairo` (publication figures)

The ROS package version is `bikelab_process` 0.1.0.

All seven offline EKF instances explicitly store the
`robot_localization` 3.5.4 process-noise matrix and initial-estimate matrix in
the two YAML files. The process-noise diagonal is:

```text
[0.05, 0.05, 0.06, 0.03, 0.03, 0.06,
 0.025, 0.025, 0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015]
```

The initial covariance is `1e-9 * I(15)`. These are the verified
`robot_localization` 3.5.4 defaults, now copied into the experiment
configuration so an installed-package default cannot silently change a run.
The production launch now defaults to `yaw_rate_source:=raw_gyro_z`.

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

The wrapper refuses a formal run when the `gps_fusion` Git scope is dirty,
without requiring unrelated paths in the parent repository to be clean. It
also refuses to overwrite the bag or any sidecar and writes:

```text
<output>.provenance.start.json
<output>.provenance.json
<output>.run.log
```

The provenance records include the Git commit and scoped status, exact
command, effective YAML content and hash, dependency versions, input/output
hashes, output topic counts and bag information, timestamps, exit status, and
the run-log hash. `ALLOW_DIRTY_GPS_FUSION=1` is for development runs only and
must not be used for a paper result.

Evaluate a new result:

```bash
bash scripts/evaluate_four_way_comparison.sh \
  results/local_runs/four_way_20260724_r01 \
  results/local_runs/four_way_20260724_r01_evaluation.json
```

For a paper run, the recommended interface is the combined post-processing
wrapper. Both paths must be inside this project, and its second argument must
be a new directory:

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/four_way_20260724_r01 \
  results/local_runs/four_way_20260724_r01_release
```

It runs the standard evaluation, RTK-stratified evaluation, publication-figure
generation, and artifact manifest/checksum generation in that order. The
output directory contains `four_way_evaluation.json`, `rtk_quality.json`,
`rtk_quality_timeline.csv`, `publication/`, `artifact_manifest.csv`, and
`CHECKSUMS.sha256`. Checksum paths are relative to the project root, so run
`sha256sum --check <release-dir>/CHECKSUMS.sha256` from `gps_fusion/`.

Stratify the result by receiver quality using the original GNSS bag:

```bash
ros2 run bikelab_process rtk_quality_evaluate \
  --gnss-bag data/raw/gnss/rosbag2_2026_05_26-17_05_37 \
  --result-bag results/local_runs/four_way_20260724_r01 \
  --out results/local_runs/four_way_20260724_r01_rtk.json \
  --csv results/local_runs/four_way_20260724_r01_rtk_timeline.csv
```

The predefined strata are `all`, `fixed`, `fixed_hacc` (fixed and
`hAcc <= 0.1 m`), and `stable_fixed` (the same quality after at least 5 s of
continuous fixed state). RTK fixed and `hAcc` are same-receiver quality
indicators, not independent ground truth. New launch runs replay and record
`/ubx_nav_pvt` and `/ubx_nav_hp_pos_llh` for auditability; neither topic is
fused into an EKF.

Generate non-overwriting paper figures and their source tables:

```bash
bash scripts/generate_publication_figures.sh \
  --bag results/local_runs/four_way_20260724_r01 \
  --evaluation-json results/local_runs/four_way_20260724_r01_evaluation.json \
  --rtk-json results/local_runs/four_way_20260724_r01_rtk.json \
  --out results/local_runs/four_way_20260724_r01_figures
```

This creates SVG and PNG trajectories, an automatic local zoom, G1–G4
translation-only position-discrepancy CDF/box plots, yaw-error time/CDF/box
plots, raw-gyro versus AHRS-rate plots, an RTK status/`hAcc` plot, CSV source
tables, captions, and a generation manifest. The position plots use the same
time matching and per-group translation alignment as the evaluator.

## Four-Way Result Summary

The historical full replay used `start_offset=300 s`, real-time playback, and
one common GNSS input for all downstream comparison groups.

G1 is not the raw `/fix` topic. It is the common map-frame position produced by
`/fix -> navsat_transform_node -> /odometry/gps_common`; it has no comparison
EKF and no observable yaw. Because the upstream common transform uses GNSS
course and velocity, it must not be described as an end-to-end pure-GPS
estimator.

| Group | Recorded output rate | Median/P95 yaw disagreement with fix-derived course |
|---|---:|---:|
| Common GPS-position input baseline (G1) | 3.421 Hz | N/A |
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
but it is not bit-for-bit reproducible from the current source snapshot. Git
commit `fa3237c` establishes the first auditable repository baseline; it does
not retroactively identify the code that generated the historical bag. The
new full real-time result still has to be generated from the final clean
experiment commit with the provenance wrapper above.

## Publication and Privacy

- The raw bag contains exact WGS84 positions and a complete route.
- It also contains `/rosout`, RTCM/NTRIP-related topics, and parameter data.
- Review route privacy, consent, and correction-data redistribution rights
  before public release.
- Files larger than GitHub's normal limits are ignored. Publish them through a
  DOI repository such as Zenodo/OSF, or install Git LFS and update the policy.
- Code is covered by the repository-level [MIT license](LICENSE).
- [CITATION.cff](CITATION.cff) exists with an organizational placeholder; the
  final authors, ORCID identifiers, release DOI, and paper DOI still require
  owner confirmation.
- [DATA_LICENSE.md](DATA_LICENSE.md) explicitly withholds public data
  redistribution until ownership, participant consent, route privacy,
  RTCM/NTRIP rights, and a final dataset license are confirmed.
- Generate a versioned manifest and checksum file for the selected release
  paths with `scripts/generate_artifact_manifest.py`. Its default exclusions
  include `archive/`, ROS build/install/log trees, and Python caches; the
  approximately 724 MB copied temporary snapshot must remain excluded.
