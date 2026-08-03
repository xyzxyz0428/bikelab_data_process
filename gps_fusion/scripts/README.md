# Scripts

The complete ROS 2 package is stored at:

```text
ros2_ws/src/bikelab_process/
```

The required `ublox_ubx_msgs` 0.7.4 message package is included at:

```text
ros2_ws/src/ublox_ubx_msgs/
```

It is third-party Apache-2.0 code from `ublox_dgnss`; its upstream license is
retained in that directory.

It was copied from the current working source on 2026-07-24. Build/install
directories from the original `/tmp` snapshot were not reused because they
contained stale code, absolute symlinks, and broken egg links.

Primary pipeline files:

- `bikelab_process/gnss_course_to_imu.py`
- `bikelab_process/imu_file_player.py`
- `bikelab_process/comparison_sensor_gate.py`
- `bikelab_process/fix_after_course_gate.py`
- `launch/offline_four_way_compare.launch.py`
- `config/offline_four_way_compare.yaml`
- `bikelab_process/four_way_compare_evaluate.py`

Convenience wrappers:

- `build_ros2_workspace.sh`
- `run_four_way_comparison.sh`
- `evaluate_four_way_comparison.sh`

The source snapshot was not tied to an exact historical Git commit. Create a
commit before producing a paper-release result.
