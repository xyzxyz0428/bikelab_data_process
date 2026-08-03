# Recorded Processing Environment

The paper-reproduction environment was captured on 2026-08-03. Exact package
versions are stored in `system_packages.lock`; the table below gives the main
runtime components.

| Component | Version |
|---|---|
| Operating system | Ubuntu 22.04 |
| ROS distribution | ROS 2 Humble |
| Python | 3.10.12 |
| `robot_localization` | 3.5.4 |
| `rosbag2` | 0.15.15 |
| `tf2_ros` | 0.25.18 |
| `ublox_ubx_msgs` | 0.7.4 |
| `bikelab_process` | 0.1.0 |
| pycairo / ROS dependency | 1.20.1 / `python3-cairo` |

`ublox_ubx_msgs` comes from the `ublox_dgnss` project:

```text
https://github.com/aussierobots/ublox_dgnss
```

Version 0.7.4 of the message-definition package and its Apache-2.0 license are
vendored under `scripts/ros2_ws/src/ublox_ubx_msgs/`. The original historical
experiment did not preserve its exact upstream commit. The current release
environment fixes the selected upstream source in `paper_release.repos`:

```text
f4fdcf77f1427ef92195e064e42232855f016256
```

This commit pin applies to future reproduction; it does not retroactively
prove which checkout generated the archived historical bag.

## EKF Version and Effective Parameters

The installed Debian package is recorded exactly as:

```text
ros-humble-robot-localization=3.5.4-1jammy.20260422.083844
```

Every offline EKF now explicitly stores the verified
`robot_localization` 3.5.4 process-noise and initial-estimate matrices in its
YAML configuration. Reproduction therefore does not depend on the defaults of
another installed `robot_localization` build. The process-noise diagonal is:

```text
[0.05, 0.05, 0.06, 0.03, 0.03, 0.06,
 0.025, 0.025, 0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015]
```

The initial estimate covariance is `1e-9 * I(15)`.

## Python Package Resolution

The current machine has Ubuntu NumPy 1.21.5 and a user-site NumPy 2.2.6; the
latter shadows the Debian package during normal Python execution. The apt
matplotlib binary on this machine is incompatible with that NumPy ABI. The
publication-figure program therefore uses pycairo 1.20.1 directly and does not
depend on matplotlib. `bikelab_process` declares the ROS runtime dependency as
`python3-cairo`. This detail is preserved in `system_packages.lock` and should
not be silently changed for a formal rerun.

## Per-Run Capture

`scripts/run_four_way_comparison.sh` calls the provenance collector before and
after each run. Its JSON sidecars capture the actual Git commit, scoped clean
status, command, effective YAML content and hash, ROS/RMW environment,
dependency versions, input/output hashes, output bag information and topic
counts, log hash, timestamps, and exit status. These per-run records are the
authoritative environment description for a result; this directory is the
human-readable project-level lock.
