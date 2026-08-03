# Data

`data/raw/` holds local copies of the GNSS bag and IMU CSV used by this test.
The files are ignored by Git and must not be edited in place.

`MANIFEST.csv` records their paths, sizes, and SHA-256 hashes.
`manifests/input_rosbag_metadata.yaml` keeps the GNSS topic inventory without
including the DB3 file.

Write new outputs under `results/local_runs/`.
