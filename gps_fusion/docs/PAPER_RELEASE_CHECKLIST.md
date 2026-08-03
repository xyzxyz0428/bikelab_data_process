# Dataset Paper Release Checklist

Checked items describe completed repository/tooling work. Items that depend on
the forthcoming full run or owner/legal confirmation remain unchecked.

## Source and Configuration Readiness

- [x] Establish the first auditable repository baseline at Git commit
      `fa3237c`.
- [x] Limit Git/run cleanliness checks to `gps_fusion` so unrelated parent
      repository changes are not included in the experiment commit.
- [x] Explicitly store the verified `robot_localization` 3.5.4
      `process_noise_covariance` and `initial_estimate_covariance` matrices in
      all seven offline EKFs.
- [x] Set the production default yaw-rate source to `raw_gyro_z`.
- [x] Keep AHRS absolute heading diagnostic-only.
- [x] Configure future runs to replay and record `/ubx_nav_pvt` and
      `/ubx_nav_hp_pos_llh` without fusing them.
- [ ] Commit the final experiment source after all tooling/tests are complete.
- [ ] Record the final experiment commit hash here and in the paper archive.

## Final Experiment and Provenance

- [ ] Rerun the complete four-way comparison at 1x real-time playback from the
      final clean commit.
- [ ] Confirm that no obsolete `/compare/g01_gps_position` node is present.
- [ ] Confirm all required result and quality topics and message counts.
- [ ] Preserve the automatically generated start/final provenance JSON and
      full run log.
- [ ] Verify that provenance contains the exact Git commit, scoped clean state,
      command, dependency versions, effective YAML, input/output hashes, topic
      counts, duration, timestamps, and exit status.
- [ ] Generate the standard four-way evaluation JSON with the committed
      evaluator.
- [ ] Generate RTK-stratified JSON and epoch CSV with the committed evaluator.
- [ ] Confirm all new output paths were unique and no archived result was
      overwritten.

## Evaluation and Publication Artifacts

- [x] Implement four predefined quality strata: `all`, `fixed`, `fixed_hacc`,
      and `stable_fixed`.
- [x] Define default thresholds (`hAcc <= 0.1 m`, 5 s stable-fixed residence,
      and 1 s maximum state gap) and store effective values in each report.
- [x] Label RTK fixed as a high-quality same-receiver pseudo-reference, not
      independent ground truth.
- [x] Implement non-overwriting SVG/PNG trajectory, local zoom,
      translation-only position-discrepancy, yaw-error, yaw-rate, and RTK
      status/`hAcc` figure generation with source CSV tables, captions, and a
      generation manifest.
- [x] Implement explicit-path, non-overwriting release manifest and SHA-256
      generation with `archive/`, build/install/log trees, and caches excluded
      by default.
- [ ] Generate and visually inspect all figures from the new full run.
- [ ] Generate the final versioned release manifest and checksum list after all
      result artifacts are complete.
- [ ] Verify every released file against the final checksum list.

## Scientific Claims

- [x] Describe GNSS course as direction of motion, not independent body yaw.
- [x] Describe G1 as the common GPS-position input baseline, not raw `/fix` or
      an end-to-end pure-GPS estimator.
- [x] Describe `/fix`-based errors as internal consistency diagnostics.
- [x] State that RTK fixed and `hAcc` come from the same receiver as `/fix`.
- [x] Do not claim absolute positioning or body-yaw improvement without
      independent truth.
- [x] Separate real-time results from 10x development runs.
- [x] Report speed and course-accuracy gates.
- [x] Document the current raw-gyro bias, temperature, time-offset, and
      covariance limitations.
- [ ] Update tables, captions, and paper text with the new full-run values only
      after the reports are frozen.

## Data and Privacy — Owner Confirmation Required

- [ ] Confirm data ownership and participant consent for the intended public
      release.
- [ ] Approve exact-route publication or define a privacy-preserving release.
- [ ] Review `/rosout`, parameters, host/user identifiers, and
      correction-service content.
- [ ] Confirm RTCM/NTRIP redistribution rights or define a verified exclusion
      rule.
- [ ] Select and publish the final dataset license, or mark access as
      restricted.
- [ ] Confirm the distribution channel for large files (DOI repository or an
      approved Git LFS policy).
- [ ] Perform a final release audit showing that the approximately 724 MB
      `archive/copied_tmp_snapshot` is absent.

## Repository Metadata

- [x] Add the repository-level MIT `LICENSE` for code.
- [x] Add `DATA_LICENSE.md` stating that data redistribution is not currently
      licensed.
- [x] Add `CITATION.cff` with a provisional title, development version,
      repository, and organizational author placeholder.
- [ ] Replace the citation placeholder with approved authors and ORCID
      identifiers.
- [ ] Add the dataset DOI and software archive DOI when reserved.
- [ ] Add the final paper citation after acceptance.
- [ ] Tag the exact approved paper-release version.
