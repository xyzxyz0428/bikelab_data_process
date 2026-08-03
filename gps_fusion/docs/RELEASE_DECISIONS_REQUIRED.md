# Release Decisions Requiring Owner Confirmation

The software is released under the repository-level MIT license. Public release
of the recorded data remains blocked until the dataset owner records the
following decisions. These statements must not be inferred from the code or
sensor files.

## Authors and Citation

- [ ] Replace the organizational placeholder in `CITATION.cff` with the final
      author list and optional ORCID identifiers.
- [ ] Add the dataset DOI and paper DOI after they have been reserved.
- [ ] Confirm the release version and date.

## Dataset License

- [ ] Confirm ownership of the raw and derived data.
- [ ] Select the approved public data license, or explicitly mark the data as
      access-restricted.
- [ ] Record any separate terms for third-party receiver messages, maps, or
      correction-service content.

## Privacy and Consent

- [ ] Confirm participant consent covers public release for the intended uses.
- [ ] Approve publication of the exact WGS84 route, or publish an approved
      privacy-preserving representation instead.
- [ ] Review `/rosout`, parameter events, host/user identifiers, and other
      diagnostic content before publishing a raw bag.

## RTCM/NTRIP Rights

- [ ] Confirm whether the correction-service agreement permits redistribution
      of recorded RTCM/NTRIP-related messages and metadata.
- [ ] If redistribution is not permitted, define and verify an exclusion or
      redaction rule before creating the public dataset archive.

Until every applicable item is confirmed, `DATA_LICENSE.md` remains the
authoritative statement: the data are not licensed for public redistribution.
