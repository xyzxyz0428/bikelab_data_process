# Results

This directory contains outputs from workflow development and one fixed-commit
test-segment run. It does not contain results for the full BikeLab dataset.

| Path | Contents |
|---|---|
| `four_way_comparison/paper_20260803_3268094/` | fixed-commit 1x validation run; legacy directory name |
| `four_way_comparison/full_run/` | older full replay with no recorded source commit |
| `four_way_comparison/final_smoke/` | 91.9 s launch smoke test |
| `single_fusion/` | earlier single-pipeline checks |
| `heading_validation/` | AHRS heading comparison tables |
| `input_validation/` | input preflight report |
| `local_runs/` | destination for new outputs |

Start with the [fixed-commit run notes](four_way_comparison/paper_20260803_3268094/RUN_NOTES.md).
Its `analysis/` directory contains the evaluation JSON, RTK quality report,
plots, source tables, and run-specific checksums.

Result bags and logs remain local because they are large. Each new run must use
a new path; the scripts refuse to overwrite existing output.

`MANIFEST_v0.1.0-dev_3268094.csv` and its checksum file describe the repository
snapshot that created them. They are retained as history and are not updated
when documentation changes.
