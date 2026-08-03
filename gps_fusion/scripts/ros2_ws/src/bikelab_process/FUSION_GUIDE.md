# Offline GPS/IMU Fusion Guide

The recommended entry point is `offline_gps_imu_fusion.launch.py`. The legacy
`bike_gps_imu_*.launch.py` files and legacy YAML files are retained only to
reconstruct historical experiments; do not use them as entry points for new
results.

## Current Fusion Architecture

- Raw IMU CSV dtype 64/65 records are merged by timestamp and published on
  `/imu/data_clean`.
- IMU records older than the first `/clock` message are skipped, preventing
  approximately 195.7 seconds of stale data from being sent to the EKF in a
  burst.
- In the current motion dataset, the AHRS absolute heading has a median error
  of approximately 48° against each of two GNSS-derived course references, and
  the error cannot be corrected with a single fixed angular offset. The
  physical root cause has not been determined, so this heading is currently
  excluded from the EKF.
- The IMU provides only yaw rate at approximately 20 Hz. GNSS course provides
  absolute yaw when speed is at least 2 m/s and course accuracy is no greater
  than 30°.
- GNSS ground speed is used as the bicycle's forward velocity in `base_link`,
  together with a zero lateral-velocity constraint.
- `/fix/fusion` is released only after waiting 0.5 seconds following the first
  valid GNSS course sample, preventing navsat from initializing while heading
  is unobservable.
- The local EKF publishes `odom -> base_link`; the global EKF publishes
  `map -> odom`; `navsat_transform_node` uses the global odometry yaw.
- By default, the launch file runs this offline task in `ROS_DOMAIN_ID=73` to
  reduce the risk of incorporating live topics.

The original AHRS orientation is still recorded in the result bag for
diagnostics, but it does not participate in the current EKF. The
`mount_yaw_offset_rad` and `imu_yaw_variance_rad2` parameters affect only this
diagnostic orientation; they do not change the fused yaw currently supplied by
GNSS course.

## 1. Build and Input Checks

```bash
cd /path/to/gps_fusion
repo_root="$(pwd)"
cd scripts/ros2_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select bikelab_process
source install/setup.bash

ros2 run bikelab_process fusion_preflight \
  --bag "${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  --imu-csv "${repo_root}/data/raw/imu/imu_20260526_170222.csv"
```

The preflight check validates bag topics and types, storage and header times,
required IMU columns, finite values, CRC/end markers, strictly monotonic
timestamps, dtype 64/65 rates, and the matching rate within 80 ms. It rejects
historical bags that were re-recorded from replay without `--use-sim-time`.

The following has been confirmed for this dataset:

- `/fix` contains 8796 messages at approximately 5.704 Hz;
  `/ubx_nav_vel_ned` contains 8702 messages at approximately 5.644 Hz.
- dtype 64 and dtype 65 each contain 34751 records at approximately 20 Hz, with
  100% valid CRC/end markers.
- The IMU/AHRS matching rate within 80 ms is 100%, with a median nearest time
  difference of approximately 0.666 ms.
- The shared IMU/GPS time span is approximately 1541.833 seconds; the IMU
  starts approximately 195.674 seconds before the bag.

## 2. Production Run

```bash
ros2 launch bikelab_process offline_gps_imu_fusion.launch.py \
  bag:="${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  imu_file:="${repo_root}/data/raw/imu/imu_20260526_170222.csv" \
  output_bag:="${repo_root}/results/local_runs/fused_gps_imu_course_v1" \
  playback_rate:=1.0
```

The output path must not already exist; the launch file refuses to overwrite it
before starting any node. If a critical node or the recorder exits early, the
entire pipeline also stops. Keep `playback_rate:=1.0` for production
benchmarks. Accelerated playback is affected by DDS, timers, and host
scheduling, which can reduce the actual output rate captured by the recorder.

Use a separate new output directory for a short-segment test, for example:

```bash
ros2 launch bikelab_process offline_gps_imu_fusion.launch.py \
  bag:="${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  imu_file:="${repo_root}/data/raw/imu/imu_20260526_170222.csv" \
  output_bag:="${repo_root}/results/local_runs/fusion_smoke_1450" \
  start_offset:=1450.0 playback_rate:=1.0 ros_domain_id:=74
```

## 3. Automated Evaluation

```bash
ros2 run bikelab_process fusion_result_evaluate \
  --bag "${repo_root}/results/local_runs/fused_gps_imu_course_v1" \
  --out "${repo_root}/results/local_runs/fused_gps_imu_course_v1_evaluation.json"
```

When a new bag contains `/fix/fusion`, the evaluator automatically uses it as
the reference; for historical bags, it falls back to `/fix`. The evaluation
uses a WGS84 local tangent plane and temporal interpolation, and checks topics,
frames, child frames, TF, non-finite values, and diagnostics. It also reports
differences between GNSS course, the original AHRS yaw, and trajectory-derived
course, as well as consistency between `d(yaw)/dt` and IMU `wz`.

On 2026-07-23, a 1241.7-second motion segment with `start_offset=300 s` was
validated using 10x accelerated playback:

- `/imu/data_clean` ran at 20.000 Hz; GNSS course contained 4725 messages.
- `/odometry/gps` versus WGS84 ENU: median 0.182 m, P95 0.279 m
  (SE(2) diagnostic).
- Global odometry versus WGS84 ENU: median approximately 0.823 m, P95 2.690 m
  (SE(2) diagnostic).
- GNSS course yaw versus fix-derived course: median absolute error
  approximately 0.912°.
- Original AHRS yaw versus fix-derived course: median absolute error
  approximately 47.1°, so it still should not participate in fusion.
- The correlation between `d(AHRS yaw)/dt` and the published `wz` was
  approximately 0.934, confirming the yaw-rate sign.

`/fix/fusion` is also an EKF input, not independent ground truth. These values
can reveal coordinate-frame issues, initialization behavior, continuity, and
obvious divergence, but cannot prove that fusion is more accurate than GNSS.
The output rate from 10x playback must not be treated as a production
performance result.

## 4. Source and Scope of the AHRS Absolute-Heading Conclusion

The AHRS absolute heading comes from the dtype 65 `heading` field in the raw
CSV. With speed at least 2 m/s and nearest timestamp matching no greater than
150 ms, it was checked against the following two reference pipelines:

- u-blox VELNED: `course_enu = atan2(vel_n, vel_e)`, with 19279 matched IMU
  samples; median absolute error 48.199°, P95 78.449°.
- Course derived from local ENU position differences of `/fix`, with 18742
  matched IMU samples; median absolute error 48.055°, P95 78.595°.

The coordinate candidate with the lowest error is
`yaw_enu = -pi/2 - heading`. After dividing the matched data into four
time-ordered segments, the circular biases for the VELNED pipeline are
`-43.38°, -71.60°, -15.11°, +46.89°`; those for the fix-ENU pipeline are
`-43.30°, -71.95°, -16.57°, +45.13°`. The bias changes sign and spans more
than 117°. Even after subtracting one fixed bias over the full run, the median
error remains approximately 37°, so this cannot be treated as a single
mounting-offset problem.

The evidence is stored in:

- `results/heading_validation/velned_reference/heading_convention_summary.csv`
- `results/heading_validation/velned_reference/heading_convention_matched_samples.csv`
- `results/heading_validation/fix_enu_reference/heading_convention_summary.csv`
- `results/heading_validation/fix_enu_reference/heading_convention_matched_samples.csv`

The only rigorous conclusion supported here is: **the AHRS absolute heading in
this dataset has not been validated sufficiently for fusion, and it cannot be
corrected with a single constant.** This does not establish that the
magnetometer or AHRS hardware is damaged. GNSS course represents direction of
motion rather than ground-truth vehicle body heading, and turns and sideslip
can produce differences. The existing checks also did not strictly select
straight segments or search for time delay, and magnetic calibration,
magnetic-north/true-north settings, and the internal AHRS configuration were
not preserved. Mounting conventions, hard-iron or soft-iron interference,
magnetic declination, calibration, tilt compensation, time delay, and sideslip
are all hypotheses that remain to be tested.

## 5. Fair Four-Way Comparison Using a Single Replay

On 2026-07-23, one approximately 1240.96-second replay was completed with
`start_offset=300 s` and `playback_rate=1.0`. All four groups share the same
`/odometry/gps_common` and are initialized by a gate at the same first GPS
timestamp; the comparison EKFs do not publish TF. Group 1 directly uses GPS
position odometry because a 15-state EKF with only two-dimensional position
observations cannot observe yaw, and its arbitrary quaternion cannot be treated
as valid heading. Strictly speaking, this is a "downstream position-only
baseline": the shared upstream navsat pipeline still uses the reference course
to establish a common map transform, so it is not an end-to-end pure GPS system
that never uses course.

| Group | Heading information | Output rate | Yaw vs. fix-derived course, median/P95 |
|---|---|---:|---:|
| 1. GPS position only | None; yaw is not estimated | 3.421 Hz | N/A |
| 2. GPS + GNSS course | Course absolute yaw | 4.348 Hz | 0.817° / 4.062° |
| 3. GPS + course + raw gyro_z | Course + raw yaw rate | 19.757 Hz | 0.867° / 4.145° |
| 4. GPS + course + AHRS headingspeed | Course + AHRS yaw rate | 19.777 Hz | 0.877° / 4.158° |

Conclusions:

- Group 2 is slightly better on this internal course-consistency metric. The
  main benefit of adding yaw rate is to increase heading-output continuity to
  approximately 20 Hz, rather than to reduce absolute course error.
- Groups 3 and 4 are very close. The median yaw difference between their fused
  outputs is only 0.047°, and the median position difference is 0.00037 m.
- Raw `gyro_z` and AHRS `headingspeed` have 24818 samples with identical
  timestamps, a correlation coefficient of 0.9962, a median absolute difference
  of 0.00648 rad/s, and a P95 of 0.02583 rad/s. They provide nearly identical
  dynamic information. The player matches the nearest dtype 64 raw gyro sample
  on the dtype 65 time grid, so this comparison applies only to the currently
  paired samples and cannot determine the availability or latency of the two
  native streams.
- Group 3 is the current default recommendation: the raw `gyro_z` data path is
  more direct, and its internal metrics are only slightly better than those of
  `headingspeed`. The difference is small and does not establish that the raw
  gyro is more accurate in an absolute sense.

The position differences of the four groups relative to `/fix/fusion` are
self-referential diagnostics because `/fix/fusion` itself is a fusion input.
Their translation-only median/P95 values are, respectively,
`0.195/0.326 m`, `1.069/2.680 m`, `1.258/2.902 m`, and
`1.264/2.937 m`. These values cannot prove that Group 1 has better true
positioning accuracy, nor can they prove that fusion improves or degrades
absolute position.

Run and evaluation entry points:

```bash
ros2 launch bikelab_process offline_four_way_compare.launch.py \
  bag:="${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37" \
  imu_file:="${repo_root}/data/raw/imu/imu_20260526_170222.csv" \
  output_bag:="${repo_root}/results/local_runs/four_way_result" \
  start_offset:=300.0 playback_rate:=1.0 ros_domain_id:=75

ros2 run bikelab_process four_way_compare_evaluate \
  --bag "${repo_root}/results/local_runs/four_way_result" \
  --out "${repo_root}/results/local_runs/four_way_evaluation.json"
```

Both the output directory and report file must not already exist; the tools
refuse to overwrite them.

The full experiment bag stored in `/tmp` also recorded an early, isolated
`compare_gps_position` EKF. It continuously reported diagnostic errors because
yaw was unobservable, but it did not publish TF or provide input to any other
group. Group 1 in the table uses `/odometry/gps_common`, not that invalid
output. The node has been removed from the current launch file, which was
verified with a 91.9-second real-time short replay. The remaining error-level
diagnostics occur only during startup, before each EKF receives its first input.

## 6. Current Findings from Historical Experiments

Clean 3A was not a valid clean-IMU dual-EKF experiment: the bag published
`/imu/data_clean`, but the local and global EKFs at that time still subscribed
to `/imu/data`. Consequently, local yaw remained zero throughout the run, and
the clean IMU entered only navsat. The historical rotation of approximately
106.85° came from the static UTM/odom transform initialized by navsat, not from
divergence of the vehicle trajectory itself. `-106.85°` must not be used as a
mounting-offset correction.

The legacy experiments did not preserve the effective YAML, launch commands,
source version or hash, and the current directory has no usable Git history, so
the legacy labels cannot be reproduced rigorously. Every future production run
should retain the command, YAML, source hash, ROS version, logs, and evaluation
JSON.

## 7. Next Steps

1. Revalidate the AHRS absolute heading after searching for time delay, using
   straight segments with an RTK-fixed solution, speed at least 2--3 m/s,
   acceptable course accuracy, and a low turn rate.
2. Check stationary bias, thermal drift, and Allan variance for raw `gyro_z`,
   then decide whether to add an online bias state or apply pre-correction.
3. To demonstrate improved absolute position accuracy, perform PPK using
   RAWX/SFRBX, or use independent dual-antenna GNSS, vision, or surveyed ground
   truth. Do not use `/fix`, which already participates in fusion, to
   self-validate accuracy.
4. Retain the effective YAML, launch command, code version, ROS version, logs,
   and evaluation JSON for every production run. Treat a transient
   `No events recorded` message during startup separately from a persistent
   ERROR.
