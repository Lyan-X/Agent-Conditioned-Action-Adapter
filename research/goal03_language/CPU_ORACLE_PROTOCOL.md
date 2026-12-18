# Procedural CPU oracle diagnostic

This diagnostic uses a privileged geometric controller in the pinned LIBERO simulator. It does not use OpenVLA, Fast-RUA, camera rendering, training or official initial-state files. It is separate from the planned language benchmark and cannot establish VLA performance.

Before execution, the fixed task is candidate task 3 with procedurally sampled seeds 3300311, 3300312 and 3300313. Each physical initial state is replayed with both goal variants. The OSC pose controller receives clipped Cartesian position error divided by 0.04 m, zero rotation and an open or closed gripper command. The controller hovers 0.15 m above the target, descends to 0.025 m above the object origin, closes for 25 steps, lifts, transfers, lowers and opens. The lower target is 0.070 m above the plate origin. Phase time limits and all sampled traces are recorded in the code and output. The native LIBERO goal predicate determines completion. Grasp is a two-finger contact proxy. This is a diagnostic, and failures remain in the denominator.

The procedural states do not establish feasibility of any official development or held-out state. Do not use these results as an evaluation split or as evidence for the language interface. Changes to the controller require a new named run and preserved prior results.
