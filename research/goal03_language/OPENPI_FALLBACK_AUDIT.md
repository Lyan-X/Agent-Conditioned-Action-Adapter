# OpenPI fallback checkpoint audit

The primary OpenVLA-OFT joint checkpoint remains locked. The task permits switching to π0.5-LIBERO only if the primary cannot be integrated and the alternative is available. This audit does not change that lock or claim a model run.

## Official metadata

The [pinned LIBERO guide](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/examples/libero/README.md) points to the public OpenPI checkpoint. The [object listing](https://storage.googleapis.com/storage/v1/b/openpi-assets/o?prefix=checkpoints%2Fpi05_libero%2F) was fetched as metadata only on 2026-12-19 China time. The [lock](openpi_pi05_libero_lock.json) records the 16 object names, sizes, generations and CRC32C values, totaling 12,439,085,481 bytes. Some composite objects have no MD5. CRC32C is an integrity check and does not establish cryptographic authenticity.

The pinned policy contract accepts base and wrist RGB images, an eight-value state and a prompt. It returns seven action dimensions. The pinned LIBERO example uses a ten-action horizon and replans every five steps. The upstream general inference memory estimate is not a measurement of this deployment.

## Existing artifacts and capacity

The [read-only inventory](OPENPI_FALLBACK_INVENTORY.json) covered regular files and Git LFS objects in the authorized original project on the same filesystem. It skipped symlinks and other filesystems. It examined 36,197 files, hashed 38 size candidates and found no matching objects. No file matched the size of a large locked object. The scan does not establish what exists outside this scope.

The previous combined budget snapshot left 17,455,174 bytes after reservations. Against that snapshot, a direct copy of the alternative would need at least 12,421,630,307 additional bytes, approximately 11.57 GiB. The latest original-project filesystem observation had 33,681,408 bytes free. A current combined allocation, environment space, outputs, temporary files and concurrent growth still require separate verification. No weights were downloaded and no OpenPI inference or training was started.

## Reproduce the audit

Run the following from the project root with the project Python path configured. The first command only compares public object metadata. The second reads an explicitly selected local root and does not follow symlinks. Hashing size matches can take time.

~~~text
python -B -m acaa_goal03.openpi_checkpoint_audit --lock research/goal03_language/openpi_pi05_libero_lock.json --check-upstream
python -B -m acaa_goal03.openpi_checkpoint_audit --lock research/goal03_language/openpi_pi05_libero_lock.json --root <authorized-root>
~~~

The optional path output is disabled by default. Keep any path-bearing output private. A matching CRC32C and size identifies a candidate for further verification. The full checkpoint, preprocessing and closed-loop behavior remain untested.
