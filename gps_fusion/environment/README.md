# Environment

Versions used for the fixed-commit test run are in `system_packages.lock`.

| Component | Version |
|---|---|
| Ubuntu | 22.04 |
| ROS 2 | Humble |
| Python | 3.10.12 |
| `robot_localization` | 3.5.4 |
| `rosbag2` | 0.15.15 |
| `ublox_ubx_msgs` | 0.7.4 |
| `bikelab_process` | 0.1.0 |
| pycairo | 1.20.1 |

`paper_release.repos` is a retained legacy filename. It pins the vendored
`ublox_dgnss` source used for dependency reconstruction.

Each run's provenance JSON records the actual command, Git commit, effective
YAML, dependency versions, and input/output hashes.
