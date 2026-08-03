# Scripts

The ROS 2 workspace is under `ros2_ws/`:

```text
ros2_ws/src/bikelab_process/   project package
ros2_ws/src/ublox_ubx_msgs/   vendored message definitions (Apache-2.0)
```

## Main Commands

| Script | Purpose |
|---|---|
| `build_ros2_workspace.sh` | build the ROS 2 workspace |
| `run_four_way_comparison.sh` | replay the test segment and record G1--G4 |
| `evaluate_four_way_comparison.sh` | write the four-way evaluation JSON |
| `postprocess_four_way_run.sh` | run evaluation, RTK checks, plots, and checksums |
| `generate_publication_figures.sh` | generate comparison plots and source tables |
| `collect_run_provenance.py` | record command, Git state, versions, and hashes |
| `generate_artifact_manifest.py` | create a non-overwriting SHA-256 inventory |

`publication` and `formal_run_requested` remain in some file names and JSON
fields for compatibility with recorded results. They do not imply a
dataset-wide run.

## Build and Run

```bash
bash scripts/build_ros2_workspace.sh

bash scripts/run_four_way_comparison.sh \
  results/local_runs/validation_r01
```

The run output must be new. A clean run records:

```text
results/local_runs/validation_r01/
results/local_runs/validation_r01.provenance.start.json
results/local_runs/validation_r01.provenance.json
results/local_runs/validation_r01.run.log
```

Set `ALLOW_DIRTY_GPS_FUSION=1` only for local development runs.

## Post-Process

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/validation_r01 \
  results/local_runs/validation_r01_analysis
```

The second directory must also be new. It contains:

```text
four_way_evaluation.json
rtk_quality.json
rtk_quality_timeline.csv
publication/
artifact_manifest.csv
CHECKSUMS.sha256
```

Verify the generated checksum list from the project root:

```bash
sha256sum --check results/local_runs/validation_r01_analysis/CHECKSUMS.sha256
```

The evaluators report same-receiver consistency, not independent accuracy.
