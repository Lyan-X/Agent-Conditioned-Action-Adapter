# OpenVLA-OFT deployment evidence 001

## Scope

The official joint LIBERO checkpoint was downloaded into the authorized project directory. The [lock](openvla_model_lock.json) pins 20 inference files totaling 15,454,700,101 bytes. A second streaming pass verified every file against its locked SHA-256 or Git blob SHA-1. The pinned source revisions and [deployment protocol](OPENVLA_DEPLOYMENT_PROTOCOL.md) define the environment. No VLA-Adapter code or weights were used.

The deployed source snapshot was `46018d098b10e4f3b553cbf432ab0c0cc6f8ae4bc13a0ab245a7156f44d5b1cd`. The verification event stream had SHA-256 `23e5e35e527e16cc2a7f338ba0b606ee3f9b4c2968c4c982bd16ea126406eeff`. Private logs retain machine-specific paths and identifiers and are kept outside the public repository.

## Observed sequence

- The first download attempt preserved the first verified file after an event-logging error. The resumed download and independent verification completed.
- Pilot 001 stopped before model loading because the isolated environment lacked the upstream logging dependency `rich`. An import-only check then exposed the BDDL dependency `future`. Both are pinned in the inference requirements. The final CPU import check and pip check passed.
- Pilot 002 loaded all four checkpoint shards and initialized the model components, then failed before the first episode while creating an EGL display. No action or success rate was measured. Its event stream had SHA-256 `038723636e5a2718fcae01e5066d6309baed5870ee5e9772b59c15e7a3e6afdd`.
- A small headless-render probe reproduced the default EGL failure. A separate NVIDIA-only EGL probe resolved the EGL device to the same physical PCI address reported by the GPU inventory and successfully created a 64-by-64 context on an idle RTX 4090. This establishes renderer availability for that probe only.
- The new [NVIDIA EGL entry](../../src/acaa_goal03/verified_openvla_nvidia.py) uses the [EGL CUDA device extension](https://registry.khronos.org/EGL/extensions/NV/EGL_NV_device_cuda.txt) and [CUDA PCI query](https://docs.nvidia.com/cuda/archive/12.3.1/cuda-driver-api/group__CUDA__MEM.html). Mapping runs in a separate process before model CUDA initialization. The existing live idle-GPU and storage checks remain in effect. Integration with a real closed-loop run remains to be verified.

## Resource and evidence limits

The checkpoint verification and pilot preflights passed the 50 GiB combined project limit and 50 GiB shared free-space reserve, including the existing reservation. These were point-in-time observations. No full native regression or language-interface closed-loop comparison is established by this report. Failed attempts remain preserved in private project logs. No private server paths or GPU UUIDs are published.
