# Evaluation Method

## Scope

The four-way experiment is an ablation of direction and yaw-rate inputs on one
recorded GNSS/IMU run. It is not an independent absolute-accuracy benchmark.
GNSS position, GNSS course, and the RTK solution all originate from the same
receiver, and the two yaw-rate fields originate from the same IMU/AHRS device.

## Compared Outputs

| Group | Output | Selected observations |
|---|---|---|
| G1 | `/odometry/gps_common` | Common GPS position input; no EKF and no observable yaw |
| G2 | `/compare/g02_gps_course` | GPS `x/y` and GNSS course absolute yaw |
| G3 | `/compare/g03_gps_course_raw_gyro` | G2 plus raw-IMU-packet `gyro_z` yaw rate |
| G4 | `/compare/g04_gps_course_ahrs_rate` | G2 plus device-reported AHRS `headingspeed` yaw rate |

G1 is not the raw `/fix` message. The processing chain is:

```text
/fix -> navsat_transform_node -> /odometry/gps_common
```

`/fix` supplies WGS84 position and `navsat_transform_node` expresses it in the
common `map` frame. The upstream reference transform uses GNSS course and
velocity. G1 must therefore be described as a **common GPS-position input
baseline**, not an end-to-end pure-GPS estimator.

## GNSS-Course Consistency

`/fix/fusion` is converted from WGS84 to a local ENU frame. For center fix
index `i`, the reference direction uses the endpoints `i-5` and `i+5`:

```text
delta_east  = east[i+5]  - east[i-5]
delta_north = north[i+5] - north[i-5]
delta_time  = time[i+5]  - time[i-5]
speed       = hypot(delta_east, delta_north) / delta_time
course      = atan2(delta_north, delta_east)
```

Samples below `2 m/s` are rejected. Each reference course uses the nearest
candidate odometry yaw within `0.25 s`; the evaluator does not interpolate yaw,
does not enforce one-to-one matching, and may reuse one candidate sample. The
wrapped discrepancy is:

```text
error = wrap_to_pi(candidate_yaw - fix_derived_course)
```

The report contains circular mean bias, median absolute discrepancy, and P95
absolute discrepancy. Because the window is ten fix intervals long, its actual
duration changes with fix rate and smooths rapid turns. Because `/fix` and the
fused course are same-receiver observations, this metric is an internal
direction-consistency diagnostic, not independent body-yaw accuracy.

## Position Consistency

Candidate odometry positions are time-matched to the ENU representation of
`/fix/fusion`. Reports may remove a fixed translation, or fit one global rigid
SE(2) transform without scale. These operations expose coordinate errors,
divergence, lag, and trajectory-shape disagreement. They do not establish
absolute position accuracy because `/fix/fusion` participates in the filter.

## RTK Quality Strata

RTK quality is decoded from the original GNSS bag, independently of whether
the quality topics are recorded into a future result bag:

- carrier state: `/ubx_nav_pvt.carr_soln.status`;
- receiver-estimated horizontal accuracy: `/ubx_nav_hp_pos_llh.h_acc`;
- `h_acc` conversion: receiver units of `0.1 mm` to metres.

The formal evaluator reports four predeclared strata:

| Stratum | Selection |
|---|---|
| `all` | Every time-matched sample |
| `fixed` | Carrier solution status is RTK fixed |
| `fixed_hacc` | RTK fixed and `hAcc <= 0.1 m` |
| `stable_fixed` | `fixed_hacc` after at least 5 s continuous RTK-fixed residence |

Acquisition gaps greater than `1 s` split state runs. The numerical thresholds
are command-line parameters and are written into every result JSON. `hAcc` is a
receiver uncertainty estimate, not measured error. RTK-fixed results are
labelled high-quality same-receiver pseudo-reference results. They are not
independent ground truth.

The dataset contains no `/ubx_nav_rel_pos_ned` observations and therefore no
dual-antenna GNSS baseline heading. Single-antenna course is direction of
motion, not an independent measurement of bicycle body yaw.

## Interpretation Rules

The current evidence can support statements about:

- pipeline validity and topic coverage;
- output continuity and update rate;
- internal course consistency during motion;
- agreement between the two device-reported yaw-rate paths;
- behavior in RTK fixed, float, and high-`hAcc` intervals.

It cannot by itself support claims of improved absolute position, body-yaw, or
yaw-rate accuracy. Such claims require an independent reference receiver/INS,
dual-antenna heading, total station, motion capture, or another validated
reference system. PPP/PPK from the same rover observations provides a useful
offline reprocessing comparison, but is still not fully independent truth.
