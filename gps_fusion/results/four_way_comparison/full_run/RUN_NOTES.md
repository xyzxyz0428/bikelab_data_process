# Historical Full Four-Way Run

Status: historical formal artifact.

Processing parameters:

```text
input GNSS bag: data/MANIFEST.csv logical id gnss_bag_db3
input IMU CSV:  data/MANIFEST.csv logical id imu_ahrs_csv
start offset:   300.0 s
playback rate:  1.0
ROS domain:     75
recorded span:  1240.963506598 s
messages:       363509
```

The archived output was originally written to:

```text
/tmp/bikelab_four_way_formal_5f3tkU/result
```

The immutable report retains that original path for provenance.

Use `four_way_evaluation_v3.json`. It correctly marks the position-only
baseline yaw as unobservable and suppresses meaningless pairwise yaw metrics.

Known limitation: the bag also records an isolated
`/compare/g01_gps_position` node that was later removed because yaw was
unobservable. It did not publish TF or feed Groups 2--4. The exact historical
source commit was not preserved, so reproduce the full run with the current
fixed source before final paper publication.

