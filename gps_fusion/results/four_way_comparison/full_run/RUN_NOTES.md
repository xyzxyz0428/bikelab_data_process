# Historical Four-Way Reference Test

Status: historical reference-test output.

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

Original output path:

```text
/tmp/bikelab_four_way_formal_5f3tkU/result
```

The report retains this path as run metadata.

Use `four_way_evaluation_v3.json`. It correctly marks the position-only
baseline yaw as unobservable and suppresses meaningless pairwise yaw metrics.

Limitations: the bag also records an isolated
`/compare/g01_gps_position` node that was later removed because yaw was
unobservable. It did not publish TF or feed Groups 2--4. The exact historical
source commit was not preserved, so this output is not the fixed-source
reference test.
