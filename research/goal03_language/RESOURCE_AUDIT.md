# Resource audit — 2026-12-18

The read-only server snapshot measured 18,303,338,418 bytes for the original project and 1,964,042,888 bytes for the separate project. The combined 20,267,381,306 bytes leave 1,207,455,174 bytes before reservations under the 21,474,836,480-byte ceiling. The task brief reports approximately 17.45 MiB remaining after the previous reservations. Current reservations and concurrent growth are not independently established, so that figure is not newly available allocation. No server deployment or weight download was started.

The official joint checkpoint lists 15,939,168,050 bytes in 25 files. The 20 required inference files, excluding the optional LoRA adapter and repository metadata, are pinned in openvla_model_lock.json. The four model shards, action head, proprio projector, configuration and statistics alone total 15,452,191,345 bytes. This exceeds even unreserved headroom by 14,244,736,171 bytes. The joint checkpoint is ungated in the observed model API and its card labels it MIT. Check the upstream base-model and dependency terms before redistribution. No weights were redistributed.

A single direct download needs at least the selected file size. A separate Hub cache plus copied checkpoint can approach twice that size. An isolated environment, simulator assets, generated evidence, temporary files and the other project's growth need separate headroom. The server filesystem had 20,106,694,656 bytes free at the snapshot. D: had approximately 8.38 GB free after checkout, insufficient for a full staging copy. These are volatile snapshots.

At the observed allocation, a full checkpoint needs at least 13.27 GiB additional project capacity even if all existing reservations are ignored. Preserving the previously reported reservation leaves a lower bound of approximately 14.38 GiB additional capacity, before environment and run outputs. This is a lower bound, not authorization to expand. Recheck both projects, filesystem free space and reservations before any deployment.

At most one idle 24 GiB RTX 4090 may be used. No OpenVLA peak VRAM or speed was measured. Official source uses bfloat16 inference and 8-action chunks. For 348 episodes, 220–520 action-step limits imply up to 9,744–22,620 policy queries if all episodes reach their respective limits. At an illustrative unmeasured one second per query this is 2.7–6.3 GPU hours, excluding simulation and S2. A real pilot must measure query time, peak VRAM, EGL mapping and storage before scheduling the matrix. No paid resources were used.

The S2 pilot used only the existing frozen Fast-RUA model, read a historical scene, and streamed output back to D:. Its log records the physical GPU preflight. It did not write a model or simulator artifact to the server.

## Later read-only snapshot

A later filesystem check found 8,242,671,616 bytes free on the server filesystem. GPU inspection found all four devices busy at that instant. Neither figure is a reservation or permission to allocate. Local D: free space after the isolated CPU environment was approximately 5.81 GB. The earlier 20,106,694,656-byte filesystem snapshot was not a stable capacity guarantee.

The 9,744-query estimate applies to the initial 348 Spatial episodes at a 220-step ceiling and eight-action chunks. Early stopping can reduce it. A one-second query time is hypothetical. No S1 GPU hours or peak memory were measured. Longer cross-skill runs can require more queries. No 7B deployment was attempted.

## Final read-only snapshot

After the S2 diagnostics, project sizes remained 18,303,338,418 and 1,964,042,888 bytes. Filesystem free space was 605,356,032 bytes. No candidate directory or exact checkpoint-configuration match was found in the authorized original project. This name and configuration search cannot exclude an arbitrarily renamed artifact.

GPU availability had changed again. No Goal 03 processes were found after the jobs completed. The storage ceiling remains the binding constraint for the official checkpoint. The minimum quota increase remains 14,247,244,927 bytes if reservations are ignored, or approximately 14.38 GiB if the prior reservation estimate is retained. Filesystem free space must separately cover the checkpoint and environment. These are not allocations.


## 2026-12-18 最后只读快照

两项目仍分别为 18,303,338,418 和 1,964,042,888 字节。沿用 1,190,000,000 字节预留时，余量为 17,455,174 字节。文件系统剩余 547,135,488 字节。以上均为瞬时观察，未获得新增额度。

本地 D 盘当时约剩 2.9 GB。本地设备为 6 GiB RTX 3060 Laptop，不能替代已授权的服务器 4090 方案。未尝试在该设备上运行 7B 模型。

## 2026-12-18 additional read-only snapshot

The two project sizes remained 18,303,338,418 and 1,964,042,888 bytes. The server filesystem had 517,148,672 bytes free at this observation. The prior reservation of 1,190,000,000 bytes leaves 17,455,174 bytes under the project ceiling. The full locked checkpoint requires 15,454,700,101 bytes, so the minimum additional project quota is 15,437,244,927 bytes, approximately 14.38 GiB. Environment, output, and concurrent growth are additional. This is a requested lower bound and no new capacity was allocated.

Two official component files totaling 369,517,930 bytes were downloaded and verified on local D: only. They do not include the backbone. A later local snapshot reported 291,319,808 bytes free. No full checkpoint staging or server write was performed. Disk space and GPU availability must be checked again before deployment. The earlier GPU-hour figures remain unmeasured planning scenarios.

## 2026-12-18 after the S2 ID pilot

The read-only post-run snapshot showed unchanged project sizes of 18,303,338,418 and 1,964,042,888 bytes. The server filesystem had 500,723,712 bytes free. The used GPU was back to 18 MiB and 0% utilization. The pilot recorded 300.99 seconds of model generation and 5.556 seconds of loading. These exclude other overhead. No storage allocation changed. The minimum additional quota for the full checkpoint remains 15,437,244,927 bytes before environment and outputs. See [the S2 pilot](S2_ID_GRID_REPORT.md).

## 2026-12-18 latest read-only snapshot

The budget guard uses apparent size as reported by `du -sb`. The two authorized projects remained 18,303,338,418 and 1,964,042,888 bytes. Their combined size was 20,267,381,306 bytes. With the prior 1,190,000,000-byte reservation, the 20 GiB ceiling leaves 17,455,174 bytes. Allocated filesystem blocks can differ and must not be substituted for the guard's accounting.

The project filesystem had 52,961,280 bytes free at this observation. Free space is shared and can change. The locked inference files require 15,454,700,101 bytes. The minimum added project quota remains 15,437,244,927 bytes, about 14.38 GiB, with the prior reservation preserved. Physical capacity, environment, outputs and concurrent growth require separate headroom. No extra quota was allocated.

The [format intervention](S2_FORMAT_GRID_REPORT.md) finished on the preflighted single GPU. Its later observed utilization was 0% with 18 MiB in use. No S1 peak VRAM, inference time or rollout success has been measured.

## 2026-12-19 standard S2 postflight

The two project sizes remained 18,303,338,418 and 1,964,042,888 bytes. The shared filesystem had 34,086,912 bytes available at the final observation. The existing 1,190,000,000-byte reservation leaves 17,455,174 bytes under the 20 GiB ceiling. The official locked inference files require 15,454,700,101 bytes. At least 15,437,244,927 additional quota bytes are needed before environment, outputs and concurrent growth. Physical free space must be confirmed separately.

The two standard S2 runs each used one preflighted idle RTX 4090 with verified EGL mapping. The postflight showed all four GPUs at 0% utilization and the used device at 18 MiB. The model was loaded from the existing authorized cache. No full S1 checkpoint was deployed and no server files were written.

Local cleanup removed only recreatable installation and Python bytecode caches after verifying their paths and inactivity. Source files and historical research artifacts were preserved.

## 2026-12-19 symbolic S2 postflight

The symbolic run used the checked RTX 4090 and generated 32 outputs. Afterward the used device showed 18 MiB and 0% utilization. The two project sizes remained 18,303,338,418 and 1,964,042,888 bytes. Filesystem free space was 34,009,088 bytes at the observation. No model was downloaded and no server artifact was deployed. The minimum additional quota for S1 remains 15,437,244,927 bytes before environment and outputs.

## 2026-12-19 final read-only postflight

The two project sizes remained 18,303,338,418 and 1,964,042,888 bytes. With the existing 1,190,000,000-byte reservation, 17,455,174 bytes remain under the 20 GiB cap. The locked 15,454,700,101-byte checkpoint needs at least 15,437,244,927 additional quota bytes. Environment, outputs and concurrent growth require separate headroom. The shared filesystem had 33,763,328 bytes free at this observation. All four server GPUs had zero compute processes at postflight.

The two new S2 runs each used one preflighted RTX 4090 with verified EGL mapping. No full S1 deployment was attempted. The procedural RGB capture used local GLFW. Its local graphics utilization was not recorded at capture time. A later local check showed the display GPU in use. Subsequent state videos used CPU drawing with OpenGL disabled.

For 348 planned S1 episodes, 8-action chunks and hypothetical 220–520 step ceilings imply 9,744–22,620 policy queries if every episode reaches its ceiling. At an unmeasured one second per query this would be 2.7–6.3 GPU hours. Early stopping, query speed, simulation and S2 change the actual cost. No S1 speed or peak VRAM has been measured. The measured S2 generation time across the two new runs was about 768.3 seconds, excluding loading and other overhead.

[Sanitized snapshot](RESOURCE_POSTFLIGHT_20261219.json) · [Timing distributions](S2_CONTEXT_TIMING.json)

## Latest read-only resource check

[Snapshot](RESOURCE_CHECK_007.json) recorded at 2026-12-19T01:54:31.043137+00:00. The authorized project and peer used 18,303,338,418 and 1,964,042,888 bytes. The filesystem had 33,333,248 bytes free. With the historical 1,190,000,000-byte reservation, the 20 GiB ceiling leaves 17,455,174 bytes. The locked fresh checkpoint requires 15,454,700,101 bytes, so at least 15,437,244,927 additional quota bytes are needed before environment and output space. The inventory found 0 matching large files and 0 scan errors. No GPU was selected or allocated. GPU and EGL checks must be repeated immediately before any future job.

The read-only audit is reproducible with `scripts/audit_goal03_resources.py`. Supply the authorized SSH host, project root, peer parent and a new local output path. The peer is measured with directory metadata only. The reservation value is an assumption from the previous budget record.

## 2026-12-19 configured cache check

The [targeted cache audit](CONFIGURED_CACHE_CHECK_002.json) checked the configured Hugging Face and OpenPI cache locations for the exact locked public checkpoints. It found 0/20 matching OpenVLA files and 0/16 matching OpenPI objects in each applicable cache. This was a metadata check. It did not scan other projects or download weights. [Snapshot 001](CONFIGURED_CACHE_CHECK_001.json) retains the earlier raw checkout hash; snapshot 002 also records the LF-normalized OpenVLA lock hash for Git checkout comparisons.

The [cache audit](../../scripts/audit_goal03_configured_caches.py) follows the [pinned OpenPI cache location rule](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/shared/download.py). It only checks file sizes and readability. Any future match still requires integrity verification. The [latest postflight](RESOURCE_CHECK_018.json) found 17,455,174 bytes of quota headroom after the historical reservation and 32,923,648 bytes free on the project filesystem. The primary checkpoint still needs at least 15,437,244,927 additional quota bytes, plus physical capacity and output headroom.
