# Publication audit

## Scope

The page contains the already-public Stage 1 and Stage 2 evidence, a sanitized
Goals 03–05 development summary and selected project-generated simulator media.
No formal test data, model weights, raw private logs, private paths, credentials,
or separate private Residual implementation are included.

## Media review

The eight Goal 05 clips use four development layouts, selected for physical
feasibility. Each pair has matching initial state and distinct legal target
orders. Replays used software rendering at 512 × 512 and 20 Hz. Seven clips
used stored actions. One used the frozen controller after a float32 replay
showed drift, with stepwise comparison to stored actions and positions. Accepted
replays matched the stabilized initial state and exclusive final goal. The
manifest records position errors and checksums. No interpolated or generated
frames are used.

The drawer clip is a post-hoc selected Goal 03 development replay and is excluded
from study statistics. Stage 2 examples retain their original 64 × 64 policy
observations enlarged with nearest-neighbor scaling. These clips illustrate
individual successes and failures.

## Attribution and rights

The [Nerfies website](https://nerfies.github.io/) supplies the layout conventions.
Its source is [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The website adaptation and its attribution are documented in
[docs/ATTRIBUTION.md](../../docs/ATTRIBUTION.md). This does not set a project-wide
license.

[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) identifies its code as
MIT licensed and its demonstration datasets as CC BY 4.0. No upstream datasets or
meshes are redistributed. The media are project-generated simulator outputs.
[OpenVLA-OFT](https://github.com/moojink/openvla-oft) is MIT licensed and
[Fast-RUA](https://github.com/roboterax/Fast-RUA) provides its own Apache 2.0
license. Their weights and code are not bundled.

## Limits

The public summary includes aggregate counts and selected media. Full raw
trajectories and private execution records are not published, so the new
development results cannot be independently recomputed from this page alone.
The source hashes in the evidence index identify the frozen records reviewed.

## Goal 06.1 audit

The [current public audit](PUBLICATION_AUDIT_G061.md) records the updated media and the public concept boundary. Earlier publication records remain above.
