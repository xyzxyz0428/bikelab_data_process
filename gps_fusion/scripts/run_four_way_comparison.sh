#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
workspace_setup="${repo_root}/scripts/ros2_ws/install/setup.bash"

if [[ $# -gt 1 ]]; then
  echo "Usage: $0 [OUTPUT_DIRECTORY]" >&2
  exit 2
fi

bag_path="${GNSS_BAG_PATH:-${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37}"
imu_path="${IMU_CSV_PATH:-${repo_root}/data/raw/imu/imu_20260526_170222.csv}"
if [[ $# -ge 1 ]]; then
  if [[ "$1" = /* ]]; then
    output_path="$1"
  else
    output_path="${repo_root}/$1"
  fi
else
  output_path="${repo_root}/results/local_runs/four_way_$(date -u +%Y%m%dT%H%M%SZ)"
fi
start_offset="${START_OFFSET_SECONDS:-300.0}"
playback_rate="${PLAYBACK_RATE:-1.0}"
domain_id="${ROS_DOMAIN_ID_OVERRIDE:-75}"

if [[ ! -f "${workspace_setup}" ]]; then
  echo "Workspace is not built. Run scripts/build_ros2_workspace.sh first." >&2
  exit 2
fi
if [[ ! -d "${bag_path}" ]]; then
  echo "GNSS bag directory not found: ${bag_path}" >&2
  exit 2
fi
if [[ ! -f "${imu_path}" ]]; then
  echo "IMU CSV not found: ${imu_path}" >&2
  exit 2
fi
if [[ -e "${output_path}" ]]; then
  echo "Refusing to overwrite existing output: ${output_path}" >&2
  exit 2
fi

source "${ros_setup}"
source "${workspace_setup}"
set -u

ros2 launch bikelab_process offline_four_way_compare.launch.py \
  bag:="${bag_path}" \
  imu_file:="${imu_path}" \
  output_bag:="${output_path}" \
  start_offset:="${start_offset}" \
  playback_rate:="${playback_rate}" \
  ros_domain_id:="${domain_id}"
