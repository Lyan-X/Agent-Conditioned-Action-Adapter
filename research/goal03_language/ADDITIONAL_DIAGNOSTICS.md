# Additional Goal 03 diagnostics

## New procedural layouts

The [locked 48-episode CPU study](INDEPENDENT_LAYOUT_PROTOCOL.json) used eight new seeds shared across pick, drawer and push. All 24 state pairs restored consistently. Privileged control passed 16/16 pick, 16/16 drawer and 4/16 push episodes. Paired success was 8/8, 8/8 and 2/8 respectively. Push failures comprised three hover and nine push timeouts.

The [geometry audit](INDEPENDENT_LAYOUT_GEOMETRY.json) shows why seed and state hashes alone are insufficient. Pick and push had eight distinct task-position proxies, spanning about 32 and 34 mm. The drawer handle proxy was unchanged. These procedural states share templates and seeds and do not establish independent task generalization.

[Raw episodes](runs/g03_20261219_layout_validation_001.jsonl) · [Results](INDEPENDENT_LAYOUT_RESULTS.json)

## Drawer translations and restoration

The [translation protocol](DRAWER_LAYOUT_PROTOCOL.json) moved the cabinet range in eight fixed directions. The measured handle positions were at least 30 mm apart and 30 mm from the original. The first control attempt produced 16 execution errors before control. The [initialization audit](DRAWER_REPLAY_AUDIT.json) found that an extra reset moved static fixture geometry by 10.9–16.9 mm despite matching simulator-state hashes. Direct restoration matched the handle in 16/16 checks.

The [replay protocol](DRAWER_LAYOUT_REPLAY_PROTOCOL.json) kept the same layouts, states, controller and success predicate. The corrected [16 episodes](runs/g03_20261219_drawer_layout_replay_001.jsonl) completed without execution errors. Ten episodes and four of eight pairs passed. Four failures timed out during pull, one during approach and one during retreat after the correct goal was reached. The [original errors](DRAWER_LAYOUT_RESULTS.json) remain preserved.

This is a privileged-controller sensitivity study. The single shared seed and shifted scene definitions do not demonstrate learned-policy transfer. Other scene objects may also change during placement.

## Factorial language study

The [predeclared study](FACTORIAL_S2_PROTOCOL.json) crossed two bowl descriptions and two destinations on four previously exposed pick frames. Fast-RUA generated 32 instructions using actual local lookup calls. G and G+ each produced 16/16 complete instructions and 16/16 clean tool traces. Both target and destination contrasts passed 8/8 per arm. All four cells were complete on 4/4 frames per arm.

The deterministic tool renderer also resolves all 16 cells by construction. The tool-guided prompts and text submission tool are part of the system. The marked region has no dedicated visible marker. These are text results on reused frames, with post hoc semantic review. They do not establish a learned robot advantage or autonomous tool discovery.

[Raw outputs](runs/g03_20261219_factorial_s2_001.jsonl) · [Review](FACTORIAL_S2_SEMANTICS.json) · [Results](FACTORIAL_S2_RESULTS.json) · [Resource postflight](FACTORIAL_S2_POSTFLIGHT.json)

## Reproduction and limits

Run `python -B scripts/verify_goal03_evidence_bytes.py --revision HEAD` from the repository root to verify hash references directly in Git objects. The evidence files have explicit Git attributes to preserve the bytes used in their hashes. Run the existing CPU environment with the pinned LIBERO checkout and a fresh configuration directory. Use a new output path for each run.

~~~text
python -B -m acaa_goal03.independent_layouts summarize --input <layout-jsonl> --output <new-json>
python -B -m acaa_goal03.factorial_s2_report --raw <factorial-jsonl> --labels research/goal03_language/FACTORIAL_S2_SEMANTICS.json --output <new-json>
python -B -m acaa_goal03.drawer_replay_report --raw <drawer-replay-jsonl> --output <new-json>
~~~

No official initialization or sealed evaluation set was opened. Peer exclusions have not been verified at a comparable state level. Native OpenVLA closed-loop evaluation remains unrun. The overall Goal 03 status remains PARTIAL / BLOCKED.
