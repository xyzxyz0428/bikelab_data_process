# Results

This directory separates paper-relevant results from the retained local
temporary-file archive.

## `four_way_comparison/full_run`

Historical full real-time replay, approximately 1240.96 seconds:

- `four_way_evaluation_v3.json` is the authoritative evaluation.
- Superseded evaluator reports are retained privately under
  `archive/evaluator_lineage/` and are not part of the publishable result.
- `result/metadata.yaml` is suitable for Git.
- `result/result_0.db3` is retained locally but ignored because it exceeds the
  normal GitHub single-file limit.

The bag contains an obsolete, isolated `/compare/g01_gps_position` output.
Current evaluation does not use it. See the root README for the reproducibility
caveat.

## `four_way_comparison/final_smoke`

A 91.9-second validation of the cleaned launch topology. It is a smoke test,
not a paper performance result.

## `single_fusion/historical_course_gated_10x`

Historical accelerated diagnostic run. Its metrics are internal validation
only; 10x playback output rate is not a production performance measurement.

## `heading_validation`

Two archived comparisons of AHRS absolute heading against:

- u-blox VELNED course; and
- course derived from local ENU position differences.

These are derived result CSV files, not raw sensor data.

## `input_validation`

The original preflight JSON. It preserves absolute paths from the machine that
generated it and is retained unchanged for provenance.

## `local_runs`

Destination for newly reproduced runs. Each run should use a unique directory
and record:

- input hashes;
- Git commit;
- exact command;
- launch and YAML hashes;
- OS, ROS, Python, RMW/DDS versions;
- playback rate and start offset;
- output hashes and topic counts;
- warnings and known limitations.
