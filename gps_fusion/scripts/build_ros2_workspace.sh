#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"

if [[ ! -f "${ros_setup}" ]]; then
  echo "ROS setup file not found: ${ros_setup}" >&2
  exit 2
fi

# Avoid silently resolving dependencies from an unrelated user overlay.
unset AMENT_PREFIX_PATH CMAKE_PREFIX_PATH COLCON_PREFIX_PATH PYTHONPATH
source "${ros_setup}"
set -u
cd "${repo_root}/scripts/ros2_ws"
colcon build --symlink-install --packages-up-to bikelab_process

echo "Build complete."
echo "Source: ${repo_root}/scripts/ros2_ws/install/setup.bash"
