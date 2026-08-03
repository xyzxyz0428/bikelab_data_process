# GNSS Course Method

## Definition

GNSS course over ground is the direction of the receiver's horizontal velocity
vector. It is observable while the receiver is moving and does not require
integrating angular rate. It is therefore useful as a low-rate absolute
direction constraint.

It is not an independent measurement of bicycle body yaw. The approximation

```text
body yaw ≈ course over ground
```

is most appropriate during normal forward motion with low sideslip.

## Raw Message and Fields

```text
topic: /ubx_nav_vel_ned
type:  ublox_ubx_msgs/msg/UBXNavVelNED
```

Only four fields are used by the fusion converter:

```text
header.stamp  acquisition timestamp
g_speed       horizontal ground speed, cm/s
heading       two-dimensional heading of motion, degrees × 1e-5
c_acc         estimated course accuracy, degrees × 1e-5
```

`vel_n` and `vel_e` are available in the message but are not used by the
production converter. They can independently check the same ENU direction:

```text
yaw_enu_from_velocity = atan2(vel_n, vel_e)
```

## Coordinate Conversion

u-blox reports heading clockwise from geographic North. ROS ENU yaw is
counter-clockwise from East:

```text
heading_rad = radians(heading × 1e-5)
yaw_enu = wrap_to_pi(pi/2 - heading_rad)
```

The output quaternion is:

```text
q = [0, 0, sin(yaw_enu/2), cos(yaw_enu/2)]
```

## Quality Gate and Covariance

The current thresholds are:

```text
g_speed × 0.01 >= 2.0 m/s
c_acc × 1e-5 <= 30.0 degrees
```

Rejected measurements are not published. Accepted measurements use:

```text
yaw_variance = max(radians(c_acc × 1e-5)^2, 0.03) rad^2
```

Roll and pitch covariance are set to `999`. Angular velocity and linear
acceleration are explicitly marked unavailable in this message.

## ROS Processing Chain

```text
/ubx_nav_vel_ned
    |
    | gnss_course_to_imu.py
    v
/gnss/course_imu
    |
    | comparison_sensor_gate.py
    v
/compare_input/course
    |
    +--> Group 2 EKF: absolute yaw
    +--> Group 3 EKF: absolute yaw + raw gyro_z yaw rate
    +--> Group 4 EKF: absolute yaw + AHRS headingspeed yaw rate
```

The EKF mask selects the sixth state:

```text
[x, y, z, roll, pitch, yaw, vx, vy, vz,
 vroll, vpitch, vyaw, ax, ay, az]
                       true
```

The course input is configured with:

```text
differential: false
relative: false
```

It is therefore treated as an absolute ENU yaw observation, not an increment.

## Dataset Counts and Verification

Complete raw bag:

```text
/ubx_nav_vel_ned: 8702 messages
/fix:             8796 messages
duration:         1541.9356 s
```

Historical full four-way replay:

```text
replayed /ubx_nav_vel_ned: 5918
accepted by quality gate:  4725
published /gnss/course_imu: 4725
```

Offline verification found:

- one output for every accepted NAV-VELNED message;
- no extra course outputs;
- identical input/output timestamps;
- maximum yaw recomputation difference `2.22e-16 rad`;
- yaw covariance recomputation difference `0`;
- correct `base_link` frame and unavailable-field flags.

## Scientific Interpretation

Recommended paper wording:

> During motion, u-blox course over ground was converted from a
> North-referenced clockwise heading to ROS ENU yaw and used as a low-rate
> absolute direction constraint. Measurements below 2 m/s or with estimated
> course accuracy above 30 degrees were rejected. Course was not treated as
> independent body-heading ground truth.

Do not claim that GNSS course provides body yaw while stationary or during
arbitrary lateral motion.

## Implementation References

- `scripts/ros2_ws/src/bikelab_process/bikelab_process/gnss_course_to_imu.py`
- `scripts/ros2_ws/src/bikelab_process/bikelab_process/comparison_sensor_gate.py`
- `scripts/ros2_ws/src/bikelab_process/config/offline_four_way_compare.yaml`
- `scripts/ros2_ws/src/bikelab_process/launch/offline_four_way_compare.launch.py`
- `data/manifests/input_rosbag_metadata.yaml`

