# Native initial-relation audit

The earlier CPU matrix found one false initial region predicate. Before any official context capture, audit all native BDDL initial predicates for the same four task templates, two procedural seeds, and two goal variants. No official initial-state file is opened.

Recreate each procedural state with the matrix's seed and compare its state hash with the recorded matrix. Evaluate every native initial predicate after setting the state and again after ten stabilization steps. Record false and unsupported predicates without dropping cases. The two goal variants should share the same physical state. This is a diagnostic on already observed states.

A failed or unsupported initial predicate must stop future benchmark capture before scoring. Changing the task mapping or selecting new layouts requires a new protocol. No learned policy, camera or GPU is used.

## Amendment after audit 001

The blanket stop rule above was too broad. The native predicate evaluator also returned false for plate, ramekin and cookie region predicates in every sampled layout, including after stabilization. A placement initializer's region condition and its later native predicate evaluation cannot be assumed equivalent. The audit retains every result.

The revised capture guard checks the declared initial relation for each of the two target objects after stabilization. It preserves the complete native audit and requires equality across paired variants. Other false relations remain visible for review. They do not automatically establish a bad target mapping or a valid scene. Physical feasibility and paired expert evidence remain necessary before locking evaluation. No previous run was filtered or rescored.

The audit reproduced all 16 state hashes. Seven of eight physical states passed the target-relation check. Task 6, seed 3300331 failed. Across both variants, 26 of 112 post-stabilization predicate evaluations were false, including two target checks and 24 other checks. The before-stabilization count was 54 of 112. These are repeated predicate counts, not independent samples.
