# AHRS Absolute-Heading Validation

The CSV files in this directory are derived outputs used to assess whether the
AHRS absolute heading can be fused safely.

- `velned_reference/` uses u-blox velocity/course information.
- `fix_enu_reference/` derives course from local ENU position differences.

Both analyses show approximately 48° median absolute disagreement and a bias
that changes substantially over time. This supports retaining AHRS absolute
heading for diagnostics only. It does not prove that the AHRS hardware is
faulty because GNSS course is motion direction rather than independent body-yaw
ground truth.

