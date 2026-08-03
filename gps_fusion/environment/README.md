# Recorded Processing Environment

Environment observed on 2026-07-24:

| Component | Version |
|---|---|
| Operating system | Ubuntu 22.04 |
| ROS distribution | ROS 2 Humble |
| Python | 3.10.12 |
| `robot_localization` | 3.5.4 |
| `rosbag2` | 0.15.15 |
| `tf2_ros` | 0.25.18 |
| `ublox_ubx_msgs` | 0.7.4 |

`ublox_ubx_msgs` comes from the `ublox_dgnss` project:

```text
https://github.com/aussierobots/ublox_dgnss
```

Version 0.7.4 of the message-definition package and its Apache-2.0 license are
vendored under `scripts/ros2_ws/src/ublox_ubx_msgs/`. The exact upstream commit
was not preserved in the historical experiment. Before a paper release, record
the chosen upstream commit in a `.repos` file or container definition.
