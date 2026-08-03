# Raw Data Placement

The local checkout contains the original GNSS bag and IMU CSV beneath this
directory, but `.gitignore` excludes them from normal Git commits.

Expected paths:

```text
gnss/rosbag2_2026_05_26-17_05_37/
imu/imu_20260526_170222.csv
```

Use `../MANIFEST.csv` to verify file sizes and SHA-256 hashes after downloading
or copying the dataset. Never overwrite these inputs with processed output.

