# Four-Way Comparison

The four outputs are:

1. G1: common map-frame GPS position, no yaw;
2. G2: GPS position + GNSS course;
3. G3: G2 + raw `gyro_z`;
4. G4: G2 + AHRS `headingspeed`.

Groups 2--4 share position, course, gating, EKF settings, and frames. G3 and G4
differ only in yaw-rate input.

Directories:

- [`paper_20260803_3268094/`](paper_20260803_3268094/RUN_NOTES.md): fixed-commit
  test-segment run. The legacy name is kept because recorded metadata and
  checksums use this path.
- `full_run/`: older replay without an exact source commit.
- `final_smoke/`: short launch check.

The comparison is a workflow check on one recording. It is not an independent
accuracy benchmark or a full-dataset evaluation.
