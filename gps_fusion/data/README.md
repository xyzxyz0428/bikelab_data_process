# Data

`data/raw/` contains local, byte-identical copies of the two inputs used by the
fusion pipeline:

```text
raw/
├── gnss/rosbag2_2026_05_26-17_05_37/
│   ├── metadata.yaml
│   └── rosbag2_2026_05_26-17_05_37_0.db3
└── imu/
    └── imu_20260526_170222.csv
```

The raw files are intentionally ignored by Git. `MANIFEST.csv` records their
sizes, hashes, roles, and important ROS topics. A copy of the GNSS bag metadata
is retained in `manifests/input_rosbag_metadata.yaml` so the topic inventory can
be reviewed without distributing the DB3 file.

Treat everything under `raw/` as immutable. Processing scripts must write only
to a new directory under `results/local_runs/`.

Before public dataset release:

1. review exact-location privacy;
2. review RTCM/NTRIP redistribution rights;
3. choose a data license;
4. upload large files to a DOI repository or Git LFS;
5. replace local files with documented download instructions if necessary.

