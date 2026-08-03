# Private Local Archive

`copied_tmp_snapshot/` contains the remainder of the original 899 MB system
`/tmp` copy. No files were deleted.

`evaluator_lineage/` retains superseded v1/v2 four-way JSON reports. The
publishable results expose only the corrected v3 report.

It includes failed and exploratory runs, old build/install trees, ROS logs,
software installers, editor/browser caches, copied chat history, and other
machine-specific or potentially private content. It is excluded by
`.gitignore` and must not be published.

Selected research assets were moved without changing their contents:

- the full four-way result to `results/four_way_comparison/full_run/`;
- the cleaned-topology smoke result to
  `results/four_way_comparison/final_smoke/`;
- the input preflight report to `results/input_validation/`;
- one historical single-fusion diagnostic to `results/single_fusion/`.
