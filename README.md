# bike_lab_data_process

**bike_lab_data_process** is an open-source processing toolkit for the **Bike Lab** dataset. It is developed to support reproducible multimodal cycling research and the publication of an open-source dataset paper.

The repository includes the following processing components:

1. **raw_data_process** – preprocessing of raw multimodal recordings  
2. **gaze representation pipline with headpose_estimation** – camera calibration, helmet rig calibration, head pose estimation, and result analysis  
3. **lidar_data_process** – LiDAR processing workflow documentation, LiDAR-to-LiDAR calibration preparation, and configuration support for a vendor SDK pipeline  
4. **GPS fusion** – configuration and dataprocessing to support for a open source GPS& fusion package
5. **[Tobii video blurring](tobii_video_blur/README.md)** – face and licence-plate blurring, a concise Methods description, reproducible commands, fixed model hashes, and third-party citations/licences.
The goal of this project is to convert raw experimental recordings into structured, analysis-ready outputs while keeping the processing workflow as transparent and reproducible as possible.

---

## Project scope

`bike_lab_data_process` is designed for multimodal data collected on an instrumented bicycle platform. Depending on the experiment, the raw data may include:

- Eyetracker scene camera gaze behavior data and imu data.    
- GNSS data exported from ROS bags  
- LiDAR point clouds  
- Camera images for head pose estimation and timestamped CSV files
- Standalone imu sensor data
- Wheel speed sensor data and powermeter sensor data
- Steering angle data

At the current stage, this project supports:

- extracting and trimming valid data intervals, converting ROS bag data into CSV tables, merging selected sensor outputs into spreadsheet-friendly files  
- estimating head pose from AprilTag-based helmet rigid observations  
- preparing LiDAR-to-LiDAR extrinsic calibration and rostopic generation from pcap file for downstream LiDAR processing ,documenting LiDAR processing configuration files for reproducibility  
---

## Repository structure

Based on the current repository structure on the `main` branch, the top-level folders are:

```text
bikelab_data_process/
├── headpose_estimation/
├── lidar2lidar_calibration/
├── raw_data_process/
├── tobii_video_blur/
└── README.md
```

### Module overview

- [`tobii_video_blur/`](tobii_video_blur/README.md)  
  All available Tobii scene-video segments within the publication-selected
  recordings were processed for face and licence-plate blurring. The module
  provides portable processing and source-bound mask replay, with complete
  frame/PTS checks. Source-video availability is documented in the dataset
  index (`Tobii_video_status`). Complete human review remains pending.

- `raw_data_process/`  
  Scripts for exporting, trimming, merging, and organizing raw multimodal data.

- `headpose_estimation/`  
  Scripts for intrinsic calibration, helmet rig calibration, frame-based head pose estimation, and result analysis.  

- `lidar_data_preprocess/`  
   Scripts for the estimation of LiDAR-to-LiDAR extrinsic transforms and SDK link for generation of rostopic lidar_data_preprocess for the downstream LiDAR processing pipeline. The resulting calibration can then be converted into YAML or related configuration files, which is required by a proprietary vendor SDK. 

---

## Tested environment

This workflow has been tested with:

- **Ubuntu:** 22.04  
- **Python 3**  
Additional tools used in the workflow include:

- **ffmpeg**  
- common Python scientific packages required by the scripts  

## Additional dependency

Please prepare the ROS 2 bag export utility:

- `ros2_unbag`: <https://github.com/ika-rwth-aachen/ros2_unbag>

This package is used to export selected ROS 2 topics from `.db3` bag files into CSV format.

---

## Installation and preparation

### 1. Clone this repository

```bash
git clone https://github.com/xyzxyz0428/bikelab_data_process.git
cd bikelab_data_process
```

### 2. Prepare `ros2_unbag`

Follow the installation instructions from the upstream repository:

<https://github.com/ika-rwth-aachen/ros2_unbag>

Make sure the command below works in your ROS 2 environment:

```bash
ros2 unbag --help
```

### 3. Prepare Python environment

Depending on your setup, you may use either a system Python installation or a virtual environment. For head pose estimation, a dedicated environment is recommended. Install the required Python packages according to the repository dependency files or the imports used by each script.

---

## Processing pipeline overview

# 1. Raw data processing

This part prepares raw recordings for downstream analysis.

## 1.1 Typical original data files

A typical raw export directory may contain files such as:
```text
steering_angle_20260310_170336.csv
speed_decoded_20260310_170338.csv
rally_payload_decoded_20260310_170337.csv
imu_20260310_170336.csv
rosbag2_2026_03_10-17_10_36/
brake_sensors_force_20260603_152250.csv
```
Depending on the experiment and the export stage, additional files may also be present.
These files typically represent:

- `steering_angle_*.csv` – decoded steering angle measurements  
- `speed_decoded_*.csv` – decoded wheel speed or speed sensor output  
- `rally_payload_decoded_*.csv` – decoded payload / interface data  
- `imu_*.csv` – inertial measurement data  
- `rosbag2_*` – raw ROS 2 bag folder containing recorded GNSS topics
- brake_sensors_force_*` – brake sensors data
 
---

## 1.2 Camera data

### Step 1: Convert video to image frames (optional for headpose estimation)

Use `ffmpeg` to extract frames from a video file:

```bash
ffmpeg -i video_mjpg.avi frames/frame_%06d.png
```

**Input**
- raw video file, e.g. `video_mjpg.avi`

**Output**
- extracted image sequence in the `frames/` directory
### Step 2: Determine valid start and end time

After frame extraction, identify the valid temporal interval of the recording.

Then:

- delete invalid frames outside the selected interval  
- remove corresponding rows from the timestamp CSV file  

**Purpose**
- keep only the synchronized and valid portion of the dataset  
- ensure consistent downstream processing  

> This step is currently manual or semi-manual, depending on the workflow used for a given dataset release

---

## 1.3 lidar data

### Ros bag generation

use vendor sdk (https://github.com/RoboSense-LiDAR/rslidar_sdk)
 to generate rosbag with 3 lidar topics from pcap file.
```bash
roslaunch rslidar_sdk start.launch
```
### extract pcd from rosbag

```bash
export_lidar_frame_info_ros1.py --bag bagfile.bag --topic /rs_points_200  /rs_points_200  /rs_points_200 --out outdir
```
---

## 1.4 GPS processing

### Step 1: Export GPS topic from ROS 2 bag

Use `ros2_unbag` to export the desired topic from a ROS 2 `.db3` bag file:

```bash
ros2 unbag raw_data_process/source/rosbag2_2026_03_10-17_10_36/rosbag2_2026_03_10-17_10_36_0.db3 \
  --output-dir /raw_data_process/source/gps_csv \
  --naming "%name" \
  --export /fix:table/csv@single_file \
  --export /ubx_nav_pvt:table/csv@single_file \
  --export /ubx_nav_hp_pos_llh:table/csv@single_file \
  --export /ubx_nav_vel_ned:table/csv@single_file \
  --export /ubx_nav_cov:table/csv@single_file \
  --export /ubx_nav_status:table/csv@single_file \
  --export /ubx_nav_sat:table/csv@single_file \
  --export /ubx_rxm_rtcm:table/csv@single_file
```
---

## 1.5 cut valid time 

### Step 1: Export GPS topic from ROS 2 bag

run script extraction.py
```bash
python3 cut_bikelab_streams.py \
  --input-dir /raw_data_process/source \
  --output-dir /raw_data_process/source/cut/ \
  --start-unix-ns 1773159006000000000 \
  --end-unix-ns   1773159123000000000
```
---
## 1.6 Merge CSV files into XLSX

### Step 1: Merge selected CSV files over the valid time interval

After selecting the valid time interval, merge relevant CSV files and export them as a single Excel workbook.

```bash
python3 raw_data_process/script/merge_bikelab_csvs_to_xlsx.py   -i /raw_data_process/source   -o /raw_data_process/result/bike_interface_merged.xlsx   --start-unix-ns 1773159067578250000   --end-unix-ns 1773159563211650000
```

**Input**
- folder containing source CSV files  
- valid start and end timestamps in Unix nanoseconds  

**Output**
- merged spreadsheet file, e.g. `bike_interface_merged.xlsx`

**Typical operations**
- extract only the valid time interval  
- keep selected columns  
- export a compact spreadsheet for inspection or annotation

---
## 1.7 Analysis
Run the validation suite on the merged XLSX to generate dataset-paper figures and summary tables, including stream health, timing consistency, LiDAR frame health, and optional behavioral sanity-check plots.
```bash
python raw_data_process/script/dataset_paper_validation_suite_v3.py \
  --xlsx raw_data_process/result/bike_interface_merged_with_lidar.xlsx \
  --outdir raw_data_process/result/validation_outputs
```

Here’s the updated pipeline based on the current workflow, focusing on incorporating all the improvements and adjustments from recent steps, such as manual 2s windows, head pose quality filtering, and better tag management.

---

## 1.8 Tobii scene-video blurring

See [tobii_video_blur/README.md](tobii_video_blur/README.md) for installation
and commands, [METHODS.md](tobii_video_blur/METHODS.md) for manuscript wording,
and [THIRD_PARTY.md](tobii_video_blur/THIRD_PARTY.md) for citations and licences.

```bash
cd tobii_video_blur
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python download_models.py
python run.py --input /path/to/scenevideo.mp4 --output-dir runs/example
```

The default processes all available source frames. Exact integer-nanosecond
interval selection, optional GPU execution and saved-mask replay are described
in the module README. Raw videos, model weights and generated outputs are not
included in this code module.

# 2. Head Pose Estimation (Updated Pipeline with Bootstrap Option)

This section covers the entire process from camera calibration to world-level gaze evaluation, with the new **bootstrap option** and streamlined steps.

---

## 2.1 Save Calibration Images

### Save Calibration Images

On the local workstation:

```bash id="c19m4v"
python3 headpose_estimation/camera_calibration/save_calib_images.py \
  --ros-args \
  -p sec_per_frame:=1.0 \
  -p max_images:=60 \
  -p output_dir:=headpose_estimation/camera_calibration/calib_images
```

**Output:**

* Calibration images saved in the `calib_images` directory.

**Purpose:**

* Collect images for intrinsic camera calibration.

---

## 2.2 Run Camera Intrinsic Calibration

### Generate `camera.json`

```bash id="ldl1dw"
python3 headpose_estimation/camera_calibration/calibrate_camera_offline.py \
  --image-dir headpose_estimation/camera_calibration/calib_images \
  --cols 5 \
  --rows 7 \
  --square-size-m 0.031 \
  --output-json headpose_estimation/camera_calibration/camera.json \
  --preview-dir headpose_estimation/camera_calibration/calib_preview \
  --model pinhole
```

**Output:**

* `camera.json`
* Preview images in `calib_preview`

**Purpose:**

* Estimate camera intrinsics for the back camera.

---

## 2.3 Run Helmet Rig Calibration

### Generate `rig_calib.json`

```bash id="1ji56l"
python3 headpose_estimation/scripts/calibrate_helmet_rig.py \
  --camera headpose_estimation/scripts/camera.json \
  --config headpose_estimation/scripts/head_rig_config.json \
  --image-dir headpose_estimation/source/calibration_images \
  --output headpose_estimation/scripts/rig_calib.json
```

**Output:**

* `rig_calib.json`

**Purpose:**

* Estimate the fixed geometry of the helmet tag rig.

---

## 2.4 Run Head Pose Estimation

### Generate `headpose_output.csv`

```bash id="mtdhfh"
python3 headpose_estimation/scripts/estimate_headpose_from_frames.py \
  --camera headpose_estimation/scripts/camera.json \
  --config headpose_estimation/scripts/head_rig_config.json \
  --rig-calib headpose_estimation/scripts/rig_calib.json \
  --frame-dir headpose_estimation/source/frames_static \
  --timestamps-csv headpose_estimation/source/frames_static/timestamps.csv \
  --output-csv headpose_estimation/result/headpose_output.csv \
  --neutral-frame headpose_estimation/source/neutral.png \
  --min-head-tags 2 \
  --max-head-rmse-px 5
```

**Output:**

* `headpose_output.csv`

**Purpose:**

* Estimate frame-wise head pose.
* Export per-frame quality fields like `num_head_tags`, `visible_head_tag_ids`, `head_rmse_px`, `head_quality_ok`.

---

## 2.5 Analyze Head Pose Results

### Run Head Pose Quality Analysis

```bash id="u5hcyw"
source ~/venvs/headpose/bin/activate
python3 headpose_estimation/scripts/analyze_headpose_csv.py \
  --csv headpose_estimation/result/headpose_output.csv \
  --only-ok \
  --only-head-quality-ok \
  --min-head-tags 2 \
  --max-rmse 2 \
  --out-dir headpose_estimation/result/headpose_analysis
```

**Output:**

* Filtered CSV, angle plots, and RMSE plots.

**Purpose:**

* Filter valid head pose frames.
* Inspect head pose stability and reconstruction quality.

---

## 2.6 Build AprilTag World Baseline

### Generate `apriltag_baseline.json`

```bash id="3m2ww7"
python3 headpose_estimation/scripts/build_apriltag_baseline_from_back_camera.py \
  --camera-json headpose_estimation/scripts/camera.json \
  --frame-dir headpose_estimation/source/baseline_frames \
  --timestamps-csv headpose_estimation/source/baseline_timestamps.csv \
  --tag-family tag36h11 \
  --default-size-m 0.10 \
  --ref-tag-id 17 \
  --target-tag-ids 21,22,23,24,25,26,15,16,17,19,20,9,10,11,12,13,14 \
  --min-samples 10 \
  --max-translation-std-m 0.01 \
  --max-rotation-std-deg 2.0 \
  --output-json headpose_estimation/result/apriltag_baseline.json
```

**Output:**

* `apriltag_baseline.json`

**Purpose:**

* Define world frame `W`.
* Estimate world positions of target tags.
* Export tag quality metrics.

---

## 2.7 Extract Scene Frame Timestamps

### Generate `scene_timestamps.csv`

```bash id="0n5t6t"
python3 headpose_estimation/scripts/generate_scene_frame_timestamps.py \
  --recording-g3 headpose_estimation/source/tobii_recording/recording.g3 \
  --scene-video headpose_estimation/source/tobii_recording/scenevideo.mp4 \
  --out-csv headpose_estimation/result/scene_timestamps.csv \
  --out-dir headpose_estimation/source/scene_frames
```

**Output:**

* `scene_timestamps.csv`
* Extracted scene frames.

**Purpose:**

* Assign timestamps to Tobii scene frames.
* Align scene frames with other data streams.

---

## 2.8 Extract Target-Tag Windows

### Generate `tag_time_windows.csv`

```bash id="rflfjh"
python3 headpose_estimation/scripts/extract_tag_time_windows.py \
  --scene-timestamps-csv headpose_estimation/result/scene_timestamps.csv \
  --output-csv headpose_estimation/result/tag_time_windows.csv
```

**Output:**

* `tag_time_windows.csv`

**Purpose:**

* Split target tags into continuous evaluation windows.

---

## 2.9 Validate Tobii 2D Gaze

### Validate Raw Gaze

```bash id="asjlwm"
python3 headpose_estimation/scripts/validate_tobii_2d_with_tag_windows_v2.py \
  --tag-windows-csv headpose_estimation/result/tag_time_windows.csv \
  --scene-timestamps-csv headpose_estimation/result/scene_timestamps.csv \
  --scene-frame-dir headpose_estimation/source/scene_frames \
  --tobii-xlsx headpose_estimation/source/tobii_raw.xlsx \
  --recording-g3 headpose_estimation/source/tobii_recording/recording.g3 \
  --mode raw \
  --window-fraction-start 0.3 \
  --window-fraction-end 0.7 \
  --apriltag-baseline-json headpose_estimation/result/apriltag_baseline.json \
  --exclude-low-confidence-tags \
  --max-tag-translation-std-m 0.01 \
  --max-tag-rotation-std-deg 2.0 \
  --output-csv headpose_estimation/result/tobii_2d_validation_raw.csv
```

### Validate Fixation Gaze

```bash id="w4f4qc"
python3 headpose_estimation/scripts/validate_tobii_2d_with_tag_windows_v2.py \
  --tag-windows-csv headpose_estimation/result/tag_time_windows.csv \
  --scene-timestamps-csv headpose_estimation/result/scene_timestamps.csv \
  --scene-frame-dir headpose_estimation/source/scene_frames \
  --tobii-xlsx headpose_estimation/source/tobii_fixation.xlsx \
  --recording-g3 headpose_estimation/source/tobii_recording/recording.g3 \
  --mode fixation \
  --window-fraction-start 0.3 \
  --window-fraction-end 0.7 \
  --apriltag-baseline-json headpose_estimation/result/apriltag_baseline.json \
  --exclude-low-confidence-tags \
  --max-tag-translation-std-m 0.01 \
  --max-tag-rotation-std-deg 2.0 \
  --output-csv headpose_estimation/result/tobii_2d_validation_fixation.csv
```

**Output:**

* Per-frame CSV
* Summary CSV

**Purpose:**

* Validate Tobii gaze in image space.
* Report gaze accuracy with metrics like `distance_to_polygon_px` and normalized error by tag width.

---

## 2.10 Estimate `T_H_C1`

### Generate `T_H_C1.json`

```bash id="ffweme"
python3 headpose_estimation/scripts/calibrate_T_H_C1_via_common_board.py \
  --back-camera-json headpose_estimation/scripts/camera.json \
  --back-frame-dir new_experiment/01_T_H_C1_calibration/back_frames \
  --back-timestamps-csv new_experiment/01_T_H_C1_calibration/back_timestamps.csv \
  --scene-camera-json headpose_estimation/scripts/scene_camera.json \
  --scene-frame-dir new_experiment/01_T_H_C1_calibration/scene_frames \
  --scene-timestamps-csv new_experiment/01_T_H_C1_calibration/scene_timestamps.csv \
  --rig-calib-json headpose_estimation/scripts/rig_calib.json \
  --board-tag-ids 30,31,32,33,34,35,36,37,38,39,40,41 \
  --board-rows 4 \
  --board-cols 3 \
  --board-tag-size-m 0.040 \
  --board-gap-x-m 0.020 \
  --board-gap-y-m 0.020 \
  --tag-family tag36h11 \
  --min-board-tags-scene 2 \
  --min-board-tags-back 2 \
  --min-head-tags 2 \
  --max-pair-dt-ms 30 \
  --output-json new_experiment/result/T_H_C1.json
```

**Output:**

* `T_H_C1.json`

**Purpose:**

* Estimate the rigid transform from head frame to Tobii scene camera.

---

## 2.11 Estimate `T_W_C2`

### Generate `T_W_C2.json`

```bash id="mp2qbx"
python3 headpose_estimation/scripts/estimate_T_W_C2_from_ref17.py \
  --camera-json headpose_estimation/scripts/camera.json \
  --frame-dir headpose_estimation/source/baseline_frames \
  --timestamps-csv headpose_estimation/source/baseline_timestamps.csv \
  --ref-tag-id 17 \
  --tag-size-m 0.10 \
  --min-samples 20 \
  --max-translation-std-m 0.01 \
  --max-rotation-std-deg 2.0 \
  --output-json headpose_estimation/result/T_W_C2.json
```

**Output:**

* `T_W_C2.json`

**Purpose:**

* Estimate back-camera pose in world frame.
* Export transform quality such as `translation_std_m`, `rotation_std_deg`, `low_confidence`.

---

## 2.12 Estimate `T_C1_HUCS` and Build Transforms

### Generate `T_C1_HUCS.json`

```bash id="1l841y"
python3 headpose_estimation/scripts/estimate_T_C1_HUCS_from_tobii_2d3d.py \
  --tobii-xlsx headpose_estimation/source/tobii_raw.xlsx \
  --recording-g3 headpose_estimation/source/tobii_recording/recording.g3 \
  --scene-camera-json headpose_estimation/scripts/scene_camera.json \
  --output-json headpose_estimation/result/T_C1_HUCS.json
```

### Generate `transforms.json`

```bash id="x5zsn5"
python3 headpose_estimation/scripts/make_transforms_json.py \
  --T-W-C2-json headpose_estimation/result/T_W_C2.json \
  --T-H-C1-json headpose_estimation/result/T_H_C1.json \
  --T-C1-HUCS-json headpose_estimation/result/T_C1_HUCS.json \
  --output-json headpose_estimation/result/transforms.json
```

**Output:**

* `T_C1_HUCS.json`
* `transforms.json`

**Purpose:**

* Assemble all transforms for world-level gaze evaluation.
* Keep transform metadata in one file.

---

## 2.13 Run A/B/C Gaze Evaluation

### Generate `gaze_abc_eval.csv`

```bash id="o69iej"
python3 headpose_estimation/scripts/evaluate_gaze_abc_by_windows.py \
  --tag-windows-csv headpose_estimation/result/tag_time_windows.csv \
  --apriltag-baseline-json headpose_estimation/result/apriltag_baseline.json \
  --headpose-csv headpose_estimation/result/headpose_output.csv \
  --scene-camera-json headpose_estimation/scripts/scene_camera.json \
  --transforms-json headpose_estimation/result/transforms.json \
  --tobii-raw-xlsx headpose_estimation/source/tobii_raw.xlsx \
  --recording-g3 headpose_estimation/source/tobii_recording/recording.g3 \
  --window-fraction-start 0.3 \
  --window-fraction-end 0.7 \
  --max-sync-dt-ms 20 \
  --exclude-low-confidence-tags \
  --max-tag-translation-std-m 0.01 \
  --max-tag-rotation-std-deg 2.0 \
  --min-head-tags 2 \
  --max-head-rmse-px 5 \
  --output-csv headpose_estimation/result/gaze_abc_eval.csv
```

**Optional Strict B Mode:**

```bash id="v0ayk7"
python3 headpose_estimation/scripts/evaluate_gaze_abc_by_windows.py \
  --tag-windows-csv headpose_estimation/result/tag_time_windows.csv \
  --apriltag-baseline-json headpose_estimation/result/apriltag_baseline.json \
  --headpose-csv headpose_estimation/result/headpose_output.csv \
  --scene-camera-json headpose_estimation/scripts/scene_camera.json \
  --transforms-json headpose_estimation/result/transforms.json \
  --tobii-raw-xlsx headpose_estimation/source/tobii_raw.xlsx \
  --recording-g3 headpose_estimation/source/tobii_recording/recording.g3 \
  --window-fraction-start 0.3 \
  --window-fraction-end 0.7 \
  --max-sync-dt-ms 20 \
  --exclude-low-confidence-tags \
  --max-tag-translation-std-m 0.01 \
  --max-tag-rotation-std-deg 2.0 \
  --min-head-tags 2 \
  --max-head-rmse-px 5 \
  --b-require-both-eyes-valid \
  --output-csv headpose_estimation/result/gaze_abc_eval_strictB.csv
```

**Methods:**

* A: Tobii `Gaze point 3D`
* B: Tobii native 3D gaze ray
* C: 2D gaze + head pose reconstruction

**Output:**

* Per-row CSV
* Summary CSV

**Purpose:**

* Evaluate gaze in world coordinates.
* Compare native and reconstructed gaze formulations.

---

## 2.14 Review Results

Check:

* `tobii_2d_validation_*_summary.csv`
* `gaze_abc_eval_summary.csv`

Focus on:

* Image-space gaze quality
* A/B/C mean/median/p95
* `headpose_dt_ms`
* B valid sample count
* Head pose quality (`num_head_tags`, `head_rmse_px`)

---

# 3. LiDAR data processing

LiDAR data processing in this project relies on a **vendor SDK** that requires a **paid license**.

## 3.1 LiDAR data process preparation

Before running the downstream LiDAR processing pipeline, LiDAR-to-LiDAR extrinsic calibration is performed to prepare calibration results that can later be written into YAML or related configuration files.

### Run LiDAR-to-LiDAR calibration

```bash
python3 /lidar2lidar_calibration/script/lidar2lidar_calibration.py   --source_csv /lidar2lidar_calibration/source/indoor/b8.csv   --target_csv /lidar2lidar_calibration/source/indoor/f8.csv   --skip_header   --voxel_size 0.05   --cols 0 1 2
```

**Input**
- source point cloud CSV file  
- target point cloud CSV file  
- selected columns representing XYZ coordinates  

**Important arguments**
- `--source_csv`: source LiDAR point cloud  
- `--target_csv`: target LiDAR point cloud  
- `--skip_header`: skip CSV header row if present  
- `--voxel_size 0.05`: downsampling voxel size used during registration  
- `--cols 0 1 2`: use columns 0, 1, 2 as XYZ  

**Output**
- estimated rigid transformation from source LiDAR frame to target LiDAR frame  
- calibration results that can be manually or programmatically converted into LiDAR calibration YAML / config files for the vendor SDK pipeline  

**Purpose**
- align multiple LiDAR sensors into a common reference frame  
- prepare extrinsic parameters for downstream LiDAR processing configuration  
- support fused point cloud processing and multi-sensor spatial consistency  

> A static indoor calibration scene with sufficient geometric structure is recommended.

---

## 3.2 Open-source boundary

Because of licensing restrictions:

- the vendor SDK itself cannot be redistributed in this repository  
- SDK-dependent LiDAR processing code cannot be fully open-sourced here  

However, to support reproducibility, this project will still publish selected non-proprietary configuration files and examples, such as:

- `usr_config`  
- calibration configuration files  
- `lidar_config`  
- selected YAML configuration files used in the processing pipeline
## 3.3 export and save perception result

For exporting the RViz perception topic from a ROS1 bag file to Excel in timestamp order, use:

```bash
python3 export_markerarray_to_excel.py your_file.bag --topic /perception_info_rviz --output perception_info_rviz.xlsx   --max-rows 1000000
```
## 3.4 Notes for users

To reproduce the LiDAR processing workflow, users will need:

1. valid access to the corresponding vendor SDK  
2. an appropriate paid license from the vendor  
3. the configuration files provided in this repository  
4. compatible sensor data and environment setup  

This approach documents the experimental setup and preserves as much reproducibility as possible while respecting third-party licensing constraints.

---

## Inputs and outputs summary

| Module | Main input | Main output |
|---|---|---|
| raw_data_process | video, ROS bag, CSV files | frames, exported CSV, merged XLSX |
| headpose_estimation | images, camera config, rig config, timestamps | `camera.json`, `rig_calib.json`, `headpose_output.csv`,analysis folder|
| lidar_data_process preparation | source/target LiDAR CSV , vendor latest SDK,|  usr configs, YAML configs, rostopic generated,|

---

## Current status

This repository is under active development.

At present, the documented modules are:

- raw data processing  
- head pose estimation  
- LiDAR process preparation  

Additional modules, cleanup, dependency pinning, and example datasets may be added in future releases.

---

## Citation

If you use this repository in your research, please cite the corresponding dataset paper once published.

```bibtex
TDTDTDTDTDTD
```

---

## License

TDTDTDTDTD Please add your intended open-source license here, for example:

- MIT  
- BSD-3-Clause  
- Apache-2.0  

> Note: third-party vendor SDK components are **not** covered by the repository license and must be obtained separately from the vendor.

---

## Contact

For questions, issues, or collaboration requests, please open an issue in this repository or contact the maintainers. 
Xinyu Zhang (xinyu.zhang@tu-dresden.de)

