# Dataset Paper Release Checklist

## Reproducibility

- [ ] Commit the current source before the final experiment.
- [ ] Rerun the complete four-way comparison at real-time playback.
- [ ] Record the exact Git commit and dependency versions.
- [ ] Save the complete launch command and effective YAML.
- [ ] Save input and output SHA-256 hashes.
- [ ] Save ROS topic counts, duration, frames, and diagnostics.
- [ ] Generate the evaluation JSON with the committed evaluator.
- [ ] Confirm that no obsolete `/compare/g01_gps_position` node is present.

## Scientific Claims

- [ ] Describe GNSS course as direction of motion, not independent body yaw.
- [ ] Describe `/fix`-based errors as internal consistency diagnostics.
- [ ] Do not claim absolute positioning improvement without independent truth.
- [ ] Separate real-time results from 10x development runs.
- [ ] Report speed and course-accuracy gates.
- [ ] Document raw gyro bias and temperature treatment.

## Data and Privacy

- [ ] Review exact route coordinates and participant consent.
- [ ] Review `/rosout`, parameters, and correction-service content.
- [ ] Confirm RTCM/NTRIP redistribution rights.
- [ ] Remove machine logs, chat exports, installers, and caches.
- [ ] Select and publish a data license.
- [ ] Publish large files through Git LFS or a DOI repository.
- [ ] Verify the release against `CHECKSUMS.sha256`.

## Repository Metadata

- [ ] Add the approved code `LICENSE`.
- [ ] Add the approved data license.
- [ ] Add `CITATION.cff` with authors, title, version, and DOI.
- [ ] Add the paper citation after acceptance.
- [ ] Tag the exact paper-release version.

