#!/usr/bin/env bash
set -eo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
workspace_setup="${repo_root}/scripts/ros2_ws/install/setup.bash"
provenance_tool="${repo_root}/scripts/collect_run_provenance.py"
source_yaml="${repo_root}/scripts/ros2_ws/src/bikelab_process/config/offline_four_way_compare.yaml"
source_launch="${repo_root}/scripts/ros2_ws/src/bikelab_process/launch/offline_four_way_compare.launch.py"
installed_yaml="${repo_root}/scripts/ros2_ws/install/bikelab_process/share/bikelab_process/config/offline_four_way_compare.yaml"
installed_launch="${repo_root}/scripts/ros2_ws/install/bikelab_process/share/bikelab_process/launch/offline_four_way_compare.launch.py"
environment_lock="${repo_root}/environment/system_packages.lock"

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

for required_file in \
  "${ros_setup}" \
  "${workspace_setup}" \
  "${provenance_tool}" \
  "${source_yaml}" \
  "${source_launch}" \
  "${environment_lock}"; do
  if [[ ! -f "${required_file}" ]]; then
    echo "Required file not found: ${required_file}" >&2
    echo "Build with scripts/build_ros2_workspace.sh if the install tree is missing." >&2
    exit 2
  fi
done
for installed_file in "${installed_yaml}" "${installed_launch}"; do
  if [[ ! -e "${installed_file}" ]]; then
    echo "Installed runtime file not found: ${installed_file}" >&2
    echo "Run scripts/build_ros2_workspace.sh before the experiment." >&2
    exit 2
  fi
done
if ! cmp -s "${source_yaml}" "${installed_yaml}" || \
   ! cmp -s "${source_launch}" "${installed_launch}"; then
  echo "Installed launch/config does not match the current source tree." >&2
  echo "Run scripts/build_ros2_workspace.sh before the experiment." >&2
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
if [[ -e "${output_path}" || -L "${output_path}" ]]; then
  echo "Refusing to overwrite existing output: ${output_path}" >&2
  exit 2
fi

provenance_start="${output_path}.provenance.start.json"
provenance_final="${output_path}.provenance.json"
run_log="${output_path}.run.log"
for sidecar in "${provenance_start}" "${provenance_final}" "${run_log}"; do
  if [[ -e "${sidecar}" || -L "${sidecar}" ]]; then
    echo "Refusing to overwrite existing run artifact: ${sidecar}" >&2
    exit 2
  fi
done

git_root="$(git -C "${repo_root}" rev-parse --show-toplevel)"
git_scope="$(realpath --relative-to="${git_root}" "${repo_root}")"
scope_status="$(git -C "${git_root}" status --porcelain=v1 --untracked-files=all -- "${git_scope}")"
if [[ -n "${scope_status}" && "${ALLOW_DIRTY_GPS_FUSION:-0}" != "1" ]]; then
  echo "Refusing a formal run from a dirty gps_fusion scope:" >&2
  echo "${scope_status}" >&2
  echo "Commit the experiment code or set ALLOW_DIRTY_GPS_FUSION=1 for a non-paper run." >&2
  exit 2
fi

source "${ros_setup}"
source "${workspace_setup}"
set -u

launch_command=(
  ros2 launch bikelab_process offline_four_way_compare.launch.py
  bag:="${bag_path}"
  imu_file:="${imu_path}"
  output_bag:="${output_path}"
  start_offset:="${start_offset}"
  playback_rate:="${playback_rate}"
  ros_domain_id:="${domain_id}"
)

output_parent="$(dirname -- "${output_path}")"
if ! mkdir -p -- "${output_parent}"; then
  echo "Could not create output parent directory: ${output_parent}" >&2
  exit 2
fi
if ! (set -o noclobber; : > "${run_log}"); then
  echo "Refusing to overwrite existing run log: ${run_log}" >&2
  exit 2
fi

begin_command=(
  python3 "${provenance_tool}" begin
  --repo-root "${repo_root}"
  --output-bag "${output_path}"
  --out "${provenance_start}"
  --input "${bag_path}"
  --input "${imu_path}"
  --config "${source_yaml}"
  --config "${source_launch}"
  --config "${environment_lock}"
)
if [[ "${ALLOW_DIRTY_GPS_FUSION:-0}" != "1" ]]; then
  begin_command+=(--require-clean-git)
fi
begin_command+=(-- "${launch_command[@]}")
if ! "${begin_command[@]}"; then
  rm -f -- "${run_log}"
  exit 2
fi

provenance_started=1
provenance_finalized=0
fallback_exit_code=125

finish_provenance() {
  local recorded_exit_code="$1"
  local finish_command=(
    python3 "${provenance_tool}" finish
    --start-json "${provenance_start}"
    --output-bag "${output_path}"
    --run-log "${run_log}"
    --exit-code "${recorded_exit_code}"
    --out "${provenance_final}"
  )
  if [[ -n "${launch_rc+x}" ]]; then
    finish_command+=(--command-exit-code "${launch_rc}")
  fi
  if [[ -n "${tee_rc+x}" ]]; then
    finish_command+=(--log-exit-code "${tee_rc}")
  fi
  "${finish_command[@]}"
}

finalize_on_exit() {
  local shell_rc=$?
  if [[ "${provenance_started}" == "1" && \
        "${provenance_finalized}" == "0" && \
        ! -e "${provenance_final}" ]]; then
    provenance_finalized=1
    set +e
    finish_provenance "${fallback_exit_code:-${shell_rc}}"
  fi
}
trap finalize_on_exit EXIT

set +e
"${launch_command[@]}" 2>&1 | tee -a "${run_log}"
pipeline_status=("${PIPESTATUS[@]}")
set -e
launch_rc="${pipeline_status[0]}"
tee_rc="${pipeline_status[1]}"
overall_rc="${launch_rc}"
if [[ "${overall_rc}" == "0" && "${tee_rc}" != "0" ]]; then
  overall_rc="${tee_rc}"
fi
fallback_exit_code="${overall_rc}"

set +e
finish_provenance "${overall_rc}"
provenance_rc=$?
set -e
if [[ -e "${provenance_final}" ]]; then
  provenance_finalized=1
fi
if [[ "${provenance_rc}" != "0" ]]; then
  echo "Provenance finalization failed with code ${provenance_rc}." >&2
  if [[ "${overall_rc}" == "0" ]]; then
    overall_rc="${provenance_rc}"
    fallback_exit_code="${overall_rc}"
  fi
fi
if [[ "${provenance_finalized}" == "1" ]]; then
  trap - EXIT
fi

exit "${overall_rc}"
