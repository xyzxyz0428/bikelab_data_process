# Release Artifacts

This directory contains release-level inventories and checksums generated from
an explicitly selected set of source, documentation, input, result, and figure
paths. It must never contain the private `archive/` snapshot.

Generate a new, non-overwriting inventory with
`scripts/generate_artifact_manifest.py`. Each paper release should use a new
versioned filename and should be generated only after the final result bag,
evaluation reports, figures, and owner-approved metadata are complete.

Large raw and processed data files are represented by hashes and are not
committed to normal Git history. Public data distribution remains prohibited
until the decisions in `docs/RELEASE_DECISIONS_REQUIRED.md` are resolved.
