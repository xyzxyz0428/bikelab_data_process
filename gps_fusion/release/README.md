# Artifact Snapshots

This directory contains manifests and checksums created for earlier repository
snapshots. They are kept for traceability, not as a dataset release.

`MANIFEST_v0.1.0-dev_3268094.csv` was generated before the later documentation
cleanup. Verify it only against the commit represented by that snapshot.

New inventories must use a new filename. `generate_artifact_manifest.py`
excludes raw data, bags, logs, build outputs, caches, and `archive/` when those
paths are supplied as exclusions.
