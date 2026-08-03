#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "${script_dir}/.." && pwd)"
ros_setup="${ROS_SETUP_FILE:-/opt/ros/humble/setup.bash}"
workspace_setup="${repo_root}/scripts/ros2_ws/install/setup.bash"
gnss_bag="${GNSS_BAG_PATH:-${repo_root}/data/raw/gnss/rosbag2_2026_05_26-17_05_37}"

if [[ $# -ne 2 ]]; then
  echo "Usage: $0 RESULT_BAG OUTPUT_DIRECTORY" >&2
  exit 2
fi

if [[ "$1" = /* ]]; then
  result_bag="$1"
else
  result_bag="${repo_root}/$1"
fi
if [[ "$2" = /* ]]; then
  output_dir="$2"
else
  output_dir="${repo_root}/$2"
fi

if [[ -d "${result_bag}" ]]; then
  result_bag="$(realpath -- "${result_bag}")"
fi
output_dir="$(realpath -m -- "${output_dir}")"
for selected_path in "${result_bag}" "${output_dir}"; do
  if [[ "${selected_path}" != "${repo_root}"/* ]]; then
    echo "Combined post-processing paths must be inside ${repo_root}: ${selected_path}" >&2
    echo "Use the lower-level evaluation/figure commands for external paths." >&2
    exit 2
  fi
done

if [[ ! -f "${workspace_setup}" ]]; then
  echo "Workspace is not built. Run scripts/build_ros2_workspace.sh first." >&2
  exit 2
fi
if [[ ! -d "${result_bag}" ]]; then
  echo "Result bag directory not found: ${result_bag}" >&2
  exit 2
fi
if [[ ! -d "${gnss_bag}" ]]; then
  echo "GNSS bag directory not found: ${gnss_bag}" >&2
  exit 2
fi
if [[ -e "${output_dir}" ]]; then
  echo "Refusing to overwrite existing post-processing output: ${output_dir}" >&2
  exit 2
fi

mkdir -p "${output_dir}"
evaluation_json="${output_dir}/four_way_evaluation.json"
rtk_json="${output_dir}/rtk_quality.json"
rtk_csv="${output_dir}/rtk_quality_timeline.csv"
figure_dir="${output_dir}/publication"

bash "${script_dir}/evaluate_four_way_comparison.sh" \
  "${result_bag}" \
  "${evaluation_json}"

set +u
source "${ros_setup}"
source "${workspace_setup}"
set -u

ros2 run bikelab_process rtk_quality_evaluate \
  --gnss-bag "${gnss_bag}" \
  --result-bag "${result_bag}" \
  --out "${rtk_json}" \
  --csv "${rtk_csv}"

bash "${script_dir}/generate_publication_figures.sh" \
  --bag "${result_bag}" \
  --evaluation-json "${evaluation_json}" \
  --rtk-json "${rtk_json}" \
  --out "${figure_dir}"

manifest_args=(
  --root "${repo_root}"
  --manifest "${output_dir}/artifact_manifest.csv"
  --checksums "${output_dir}/CHECKSUMS.sha256"
  --include "${result_bag}"
  --include "${output_dir}"
)
for sidecar in \
  "${result_bag}.provenance.start.json" \
  "${result_bag}.provenance.json" \
  "${result_bag}.run.log"; do
  if [[ -f "${sidecar}" ]]; then
    manifest_args+=(--include "${sidecar}")
  fi
done

python3 "${script_dir}/generate_artifact_manifest.py" \
  "${manifest_args[@]}"

echo "Post-processing complete: ${output_dir}"
echo "Verify checksums from ${repo_root}:"
echo "  sha256sum --check ${output_dir}/CHECKSUMS.sha256"
