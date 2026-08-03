#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
workspace_setup="${repo_root}/scripts/ros2_ws/install/setup.bash"

if [[ $# -lt 1 || $# -gt 2 ]]; then
  echo "Usage: $0 RESULT_BAG [OUTPUT_JSON]" >&2
  exit 2
fi

if [[ "$1" = /* ]]; then
  result_bag="$1"
else
  result_bag="${repo_root}/$1"
fi
if [[ $# -eq 2 ]]; then
  if [[ "$2" = /* ]]; then
    output_json="$2"
  else
    output_json="${repo_root}/$2"
  fi
else
  output_json="${result_bag%/}_evaluation.json"
fi

if [[ ! -f "${workspace_setup}" ]]; then
  echo "Workspace is not built. Run scripts/build_ros2_workspace.sh first." >&2
  exit 2
fi
if [[ ! -d "${result_bag}" ]]; then
  echo "Result bag directory not found: ${result_bag}" >&2
  exit 2
fi
if [[ -e "${output_json}" ]]; then
  echo "Refusing to overwrite existing report: ${output_json}" >&2
  exit 2
fi

source "${ros_setup}"
source "${workspace_setup}"
set -u

ros2 run bikelab_process four_way_compare_evaluate \
  --bag "${result_bag}" \
  --out "${output_json}"
