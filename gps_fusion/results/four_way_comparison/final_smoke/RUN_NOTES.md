# Cleaned-Topology Smoke Run

Status: smoke test only; not used for reference-test metrics.

```text
start offset:   1450.0 s
playback rate:  1.0
ROS domain:     97
recorded span:  91.888005341 s
messages:       26629
```

This run verifies the launch after removal of the invalid position-only EKF.
The remaining error-level diagnostics are transient startup
`No events recorded` statuses before each EKF receives input.
