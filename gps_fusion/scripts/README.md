# Scripts

The complete ROS 2 package is stored at:

```text
ros2_ws/src/bikelab_process/
```

The required `ublox_ubx_msgs` 0.7.4 message package is included at:

```text
ros2_ws/src/ublox_ubx_msgs/
```

It is third-party Apache-2.0 code from `ublox_dgnss`; its upstream license is
retained in that directory.

It was copied from the current working source on 2026-07-24. Build/install
directories from the original `/tmp` snapshot were not reused because they
contained stale code, absolute symlinks, and broken egg links.

The first auditable source snapshot is Git commit `fa3237c`. It establishes a
baseline for this folder but does not identify the mutable source that created
the archived historical result. A new paper run must use the later clean
commit containing the completed experiment tooling.

Primary pipeline files:

- `bikelab_process/gnss_course_to_imu.py`
- `bikelab_process/imu_file_player.py`
- `bikelab_process/comparison_sensor_gate.py`
- `bikelab_process/fix_after_course_gate.py`
- `launch/offline_four_way_compare.launch.py`
- `config/offline_four_way_compare.yaml`
- `bikelab_process/four_way_compare_evaluate.py`
- `bikelab_process/rtk_quality_evaluate.py`
- `bikelab_process/publication_figures.py`

Convenience wrappers:

- `build_ros2_workspace.sh`
- `run_four_way_comparison.sh`
- `evaluate_four_way_comparison.sh`
- `postprocess_four_way_run.sh`
- `generate_publication_figures.sh`
- `collect_run_provenance.py`
- `generate_artifact_manifest.py`

## Fixed EKF Configuration

Both production EKFs and all five four-way/reference EKFs explicitly define
the complete 15-by-15 `process_noise_covariance` and
`initial_estimate_covariance` matrices. They reproduce the verified
`robot_localization` 3.5.4 defaults instead of depending on defaults from the
installed package. The process-noise diagonal is:

```text
[0.05, 0.05, 0.06, 0.03, 0.03, 0.06,
 0.025, 0.025, 0.04, 0.01, 0.01, 0.02, 0.01, 0.01, 0.015]
```

The initial covariance is `1e-9 * I(15)`. The production launch default is
`yaw_rate_source:=raw_gyro_z`; `ahrs_headingspeed` remains available as an
explicit comparison option. AHRS absolute heading is diagnostic only.

## Four-Way Run and Provenance

Build once, then select a new output path:

```bash
bash scripts/build_ros2_workspace.sh
bash scripts/run_four_way_comparison.sh \
  results/local_runs/four_way_paper_r01
```

The run wrapper checks that only the `gps_fusion` Git scope is clean, so dirty
files elsewhere in the parent repository do not contaminate or block the
experiment. It rejects existing outputs and automatically creates:

```text
results/local_runs/four_way_paper_r01.provenance.start.json
results/local_runs/four_way_paper_r01.provenance.json
results/local_runs/four_way_paper_r01.run.log
```

The final provenance document records the scoped Git state and commit, exact
command, full effective YAML, dependency versions, input and output SHA-256
inventories, output bag information/topic counts, log hash, timestamps, and
exit status. `ALLOW_DIRTY_GPS_FUSION=1` is reserved for non-paper development
runs. Every formal output must have a unique path.

The current production and four-way launch files replay and record
`/ubx_nav_pvt` and `/ubx_nav_hp_pos_llh` in addition to the fusion inputs.
These two quality topics do not enter an EKF; they are retained so fixed/float,
`hAcc`, and stable-fixed state can be audited in a future result. The current
RTK stratification command reads the complete quality timeline from the
original GNSS bag supplied with `--gnss-bag`.

## Evaluation and Figures

The recommended paper workflow uses the combined wrapper after a successful
run:

```bash
bash scripts/postprocess_four_way_run.sh \
  results/local_runs/four_way_paper_r01 \
  results/local_runs/four_way_paper_r01_release
```

Both arguments may be absolute or repository-relative, but they must resolve
inside `gps_fusion/` so one project-relative manifest can cover every artifact.
The second path must not exist. The wrapper sequentially creates:

```text
four_way_evaluation.json
rtk_quality.json
rtk_quality_timeline.csv
publication/
artifact_manifest.csv
CHECKSUMS.sha256
```

The artifact inventory covers the result bag, post-processing outputs, and any
available provenance/log sidecars. The lower-level commands below remain
useful for diagnostics or controlled partial regeneration. Checksum entries
are project-relative; verify them while the working directory is
`gps_fusion/`.

Run the standard four-way evaluator:

```bash
bash scripts/evaluate_four_way_comparison.sh \
  results/local_runs/four_way_paper_r01 \
  results/local_runs/four_way_paper_r01_evaluation.json
```

Run the quality-stratified evaluator:

```bash
source /opt/ros/humble/setup.bash
source scripts/ros2_ws/install/setup.bash
ros2 run bikelab_process rtk_quality_evaluate \
  --gnss-bag data/raw/gnss/rosbag2_2026_05_26-17_05_37 \
  --result-bag results/local_runs/four_way_paper_r01 \
  --out results/local_runs/four_way_paper_r01_rtk.json \
  --csv results/local_runs/four_way_paper_r01_rtk_timeline.csv
```

The output has four predeclared strata: `all`, `fixed`, `fixed_hacc`, and
`stable_fixed`. Default thresholds are `hAcc <= 0.1 m`, at least 5 s continuous
fixed residence, and a 1 s maximum state gap. RTK fixed is a high-quality
same-receiver pseudo-reference, not independent truth, because the same
receiver's `/fix` is an EKF input.

Create the publication bundle in a new directory:

```bash
bash scripts/generate_publication_figures.sh \
  --bag results/local_runs/four_way_paper_r01 \
  --evaluation-json results/local_runs/four_way_paper_r01_evaluation.json \
  --rtk-json results/local_runs/four_way_paper_r01_rtk.json \
  --out results/local_runs/four_way_paper_r01_figures
```

The figure tool uses pycairo and produces SVG/PNG figures, source CSV tables,
captions, summary values, and `generation_manifest.json`. Its position bundle
includes G1–G4 translation-only discrepancy CDF and box plots using the same
time matching and alignment as the evaluator. It rejects an existing output
directory and does not modify its input bag or reports.

## Release Inventory

Create a new versioned manifest from an explicit allow-list:

```bash
python3 scripts/generate_artifact_manifest.py \
  --root . \
  --manifest release/MANIFEST_paper_r01.csv \
  --checksums release/CHECKSUMS_paper_r01.sha256 \
  --include README.md \
  --include scripts \
  --include docs \
  --include environment \
  --include results/local_runs/four_way_paper_r01_evaluation.json \
  --include results/local_runs/four_way_paper_r01_rtk.json \
  --include results/local_runs/four_way_paper_r01_figures
```

The tool refuses to overwrite either output. Its default exclusions cover
`archive/`, ROS build/install/log directories, `__pycache__`, and `.pyc`
files. Public data release remains blocked by the owner decisions listed in
`docs/RELEASE_DECISIONS_REQUIRED.md`.
