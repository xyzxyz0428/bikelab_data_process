# AHRS Absolute-Heading Check

The CSV files compare AHRS absolute heading with two direction references from
the recorded test segment:

- `velned_reference/` uses u-blox velocity/course information.
- `fix_enu_reference/` derives course from local ENU position differences.

Both comparisons show approximately 48° median absolute disagreement and a bias
that changes over time. AHRS absolute heading is therefore kept for diagnostics
only. GNSS course is direction of motion, not independent body-yaw ground truth,
so this result alone does not show that the AHRS hardware is faulty.
