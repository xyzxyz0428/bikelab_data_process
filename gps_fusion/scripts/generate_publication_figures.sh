#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ROS_WORKSPACE="${PROJECT_ROOT}/scripts/ros2_ws"

if [[ -f /opt/ros/humble/setup.bash ]]; then
  # shellcheck disable=SC1091
  set +u
  source /opt/ros/humble/setup.bash
  set -u
fi
if [[ -f "${ROS_WORKSPACE}/install/setup.bash" ]]; then
  # shellcheck disable=SC1091
  set +u
  source "${ROS_WORKSPACE}/install/setup.bash"
  set -u
fi

export PYTHONPATH="${ROS_WORKSPACE}/src/bikelab_process${PYTHONPATH:+:${PYTHONPATH}}"

exec python3 \
  "${ROS_WORKSPACE}/src/bikelab_process/bikelab_process/publication_figures.py" \
  "$@"
