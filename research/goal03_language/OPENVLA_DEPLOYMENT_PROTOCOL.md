# OpenVLA-OFT deployment protocol

The locked joint checkpoint contains 20 inference files totaling 15,454,700,101 bytes. The [model lock](openvla_model_lock.json) records the revision and file fingerprints. The official source, Transformers fork and LIBERO are pinned in the [bridge](../../src/acaa_goal03/openvla_bridge.py). No VLA-Adapter components are used.

## Resource gate

The current authorization permits 50 GiB combined project usage and requires 50 GiB free on the shared filesystem after projected writes. Account for both project roots and the existing 1,190,000,000-byte reservation. Recheck live sizes, free space, GPU identity, memory and EGL mapping before each run. The private deployment helper limits total project growth to 28 GiB and stops with an additional 1 GiB margin. All new files belong in a fresh personal project directory.

The 2026-12-20 read-only observation found 18,303,338,418 and 1,964,042,888 bytes in the two projects, and 150,091,800,576 bytes free on the filesystem. The filesystem's user-quota query returned ESRCH and the mount reported no quota option. The project budget remains separately enforced. These observations are transient.

## Reproduction

1. Create a fresh project-local directory and an isolated Python 3.10 environment. Set temporary and cache paths inside that directory.
2. Check out the exact OpenVLA-OFT, Transformers and LIBERO revisions recorded in the bridge. Verify each Git HEAD.
3. Install [inference requirements](../../requirements/goal03-openvla-inference.txt). Import the pinned Transformers fork from its src directory. Record the full resolved package list and run pip check.
4. Fetch only the files in the model lock from its pinned revision. Verify size and SHA-256 or Git blob SHA-1 for every file. Retain partial files and failure evidence.
5. Use [the read-only evaluation entry](../../src/acaa_goal03/verified_openvla_readonly.py) with fresh overlay and output paths, the authorized project roots, reservation and one idle RTX 4090. Run B0 and B1 on the same task and state IDs.

The full deployment and runtime must be checked against live storage and GPU availability. A CPU component audit cannot establish pretrained closed-loop performance.
