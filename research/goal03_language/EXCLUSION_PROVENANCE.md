# Locked evaluation exclusion provenance

The legacy context validator accepts empty fingerprint lists when the four scope names are present. The supported entry point for new locked evaluations is now `python -m acaa_goal03.verified_openvla`. It checks evidence before invoking the unchanged historical bridge and rechecks the inputs at manifest validation. The original bridge remains available for historical reproduction. Do not use it directly to qualify a new locked evaluation.

Development runs retain their existing protocol. Native B0/B1 runs through the new entry point accept only states 0 and 1. CAPTURE opens only the registered development layouts. Locked evaluation requires `--exclusion-evidence <bundle.json>` alongside the existing manifest, exclusions and feasibility evidence arguments. No locked layout was opened or qualified by this change.

## Private evidence format

The bundle is a JSON object with `schema` set to 1, `identity_scheme` set to `namespaced_layout_id_and_sim_state_bytes_v1`, and `sources` containing exactly `stage1`, `stage2`, `residual` and `sealed`. Each source is a relative `path` and the SHA-256 of its ledger file. Each ledger contains `schema` 1, `scope`, the same `identity_scheme`, `complete` set to true, nonempty `mapping_notes`, nonempty `source_artifacts` and nonempty `records`. Each source artifact is a relative metadata file path and its SHA-256. Each record contains a `layout_id` and `state_sha256`. Layout IDs use the official `libero_spatial_t<task>_s<state>` form or the scope's own namespace, such as `stage1:<local-id>`. State hashes use the raw simulator state bytes.

The existing exclusions object must contain the exact union of SHA-256 hashes of UTF-8 layout IDs and the state fingerprints from all four ledgers. Candidate official IDs and state fingerprints are checked for overlap. Existing registry and paired expert feasibility checks still apply.

Only inventory metadata and fingerprints belong in this bundle. Do not open sealed states to populate it. Obtain authorized metadata for the independent branch and document any mapping gaps. Keep private inventories outside the public repository. A missing or unmappable inventory leaves the locked evaluation unqualified.

Integrity checks cannot prove that the declared inventory is complete, that mappings are correct, or that distinct identifiers and simulator byte hashes imply physically different layouts. Review the source inventories and physical equivalence separately before locking a split. No actual complete exclusion bundle has been produced.

## Verification

Eleven synthetic tests exercised empty and incomplete ledgers, tampering, path traversal, overlap, launch options and runtime rechecking. The tests use synthetic metadata and do not measure robot performance. The full regression attempt ran 242 tests with one skip and one error. A historical policy-export test hit Windows disk exhaustion while writing its temporary checkpoint. The failure log is retained locally. The Goal 03 subset passed with one skip. No real S1 rollout or sealed evaluation was run.

After the final test was added, 243 tests were discovered. A second run explicitly excluded the disk-intensive legacy export test and ran 242 tests with one skip and no failures. The [validation record](EXCLUSION_VALIDATION_020.json) identifies the exclusion and source hashes.
