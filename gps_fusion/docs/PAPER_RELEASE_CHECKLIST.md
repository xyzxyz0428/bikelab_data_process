# Dataset Paper Release Checklist

Checked items describe completed repository, fixed-commit experiment, and
artifact-verification work. Owner/legal decisions and remaining publication
review stay unchecked.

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
- [x] Configure the paper run to replay and record `/ubx_nav_pvt` and
      `/ubx_nav_hp_pos_llh` without fusing them.
- [x] Commit the final experiment source after all tooling/tests are complete.
- [x] Record final experiment commit
      `3268094bc1dab400ecfaabb0886cd2960f00637a` in provenance and run notes.

## Final Experiment and Provenance

- [x] Rerun the complete four-way comparison at 1x real-time playback from the
      final clean commit.
- [x] Confirm that no obsolete `/compare/g01_gps_position` topic is present in
      the fixed-commit result bag.
- [x] Confirm all required result and quality topics and message counts.
- [x] Preserve the automatically generated start/final provenance JSON and
      full run log.
- [x] Verify that provenance contains the exact Git commit, scoped clean and
      stable state, command, dependency versions, effective configuration,
      input/output hashes, topic counts, timestamps, exit status, and an empty
      integrity-error list.
- [x] Generate the standard four-way evaluation JSON with the committed
      evaluator.
- [x] Generate RTK-stratified JSON and epoch CSV with the committed evaluator.
- [x] Confirm the new result path was unique and no historical bag/result was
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
- [x] Generate all planned publication figures and source tables from the
      fixed-commit run.
- [x] Complete a human visual review of every publication PNG: no clipping,
      empty plots, or severe label overlap was found. The automatic local zoom
      is low-information and is retained as an auxiliary figure only.
- [x] Generate the fixed-commit run artifact manifest and checksum list after
      its result/evaluation artifacts are complete.
- [x] Verify every entry in the run-specific checksum list.
- [ ] Generate and approve the final public-release inventory after the data
      scope and legal decisions are resolved.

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
- [x] Update repository tables and run notes with the fixed-commit full-run
      values.
- [ ] Update and approve the external paper manuscript with the frozen values.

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
