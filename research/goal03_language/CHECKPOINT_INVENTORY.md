# Authorized checkpoint inventory

The [sanitized inventory](CHECKPOINT_INVENTORY_002.json) scanned 36,197 regular files in the authorized original project, including Git LFS objects. It skipped four symlinks and other Git metadata. No error or exact-size candidate was recorded among the required official files. Six files had been locked during inspection. No candidate file was hashed.

The search compares sizes first and hashes matching sizes only. It does not rule out a renamed, repacked, differently encoded or external checkpoint. The private path list remains outside the public artifact set. The peer project was used only for the shared-budget size check.
