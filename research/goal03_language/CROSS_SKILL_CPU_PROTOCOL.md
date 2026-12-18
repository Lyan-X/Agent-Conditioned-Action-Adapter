# Cross-skill CPU feasibility study

The official OpenVLA evaluation remains unrun. This separate study investigates whether candidate physical skills can be executed in the pinned LIBERO simulator using a privileged scripted controller. It cannot establish VLA capability or replace F.

Start with the official LIBERO-Goal task 0 (middle drawer) and task 5 (plate pushed toward the stove). Both use the same scene family as several prior candidates. Inspect a procedurally generated state at seed 3300411, including object geometry, joint axes, handle sites and native goal predicates. No official initialization file, camera, GPU or learned policy is used.

Subsequent controllers will issue only ordinary seven-dimensional robot actions. They must not set object or joint state to achieve success. Log all attempts, initial state hashes, native success, wrong goals and phase failures. New seeds and controller versions receive new run names. Freeze a small procedural evaluation matrix before running it and retain unsuccessful states. Cross-skill context tasks and official VLA evaluation remain separate future work.

## Development history, 2026-12-18

Native Goal task 0 drawer and task 5 push were inspected and attempted on a procedural seed. The first controllers hit cabinet geometry. Rotating the gripper into the drawer axis and centering the handle produced a native open predicate. The native plate start was obstructed by the cabinet for the attempted approach. The derived push task changes the plate start region, retaining the stove-front goal. A slow, low side contact then moved the plate into the goal. This is a derived task, not a native benchmark score.

All controller versions and attempted runs are retained. Paired pilot 001 used two pick targets and stopped at first native success. Pilot 002 added feedback and a longer push, and still failed to grasp the bowl on the cabinet. Pilot 003 changed the pick pair to the same bowl with two destinations. Pilot 004 continued after the first native success, opened the gripper or retreated, and checked the final native predicates. Its six successful episodes are development observations from the same seed.

## Prospective procedural validation

The freeze in CROSS_SKILL_FREEZE.json fixes the controller and dependency hashes, three new procedural seeds, the two goals for each of three skills, and all 18 attempts. A paired run restores the same unmodified procedural state for both variants. A success requires the correct native goal and no alternate goal after the scripted release or retreat and hold. Pick additionally requires no grasp at the end of release. Errors and timeouts remain in the denominator. There are no exclusions or tuning on validation results.

Pick uses a derived two-destination task, drawer compares middle and top, and push uses a derived plate start with two destination regions. These are privileged scripted feasibility checks. They do not test Fast-RUA, OpenVLA, language interfaces or learned cross-skill generalization. No official initialization files, camera rendering or GPU are used. The seeds are development-only procedural states, separate from the sealed formal evaluation.

Run the frozen validator with the pinned LIBERO checkout and previously generated candidate BDDL directory from REPRODUCTION.md. Use a new config directory and a new output file:
`python -B -m acaa_goal03.cross_skill_validate --libero-source <pinned-checkout> --candidate-dir <candidate-bddl> --config-dir <new-config> --output <new-jsonl>`.
The validator checks normalized source hashes before invoking the fixed seeds. The source checkout is also checked against the pinned commit.


## Frozen validation result

The 18 episodes in [the frozen validation](runs/g03_20261218_cpu_cross_skill_validation_001.jsonl) produced 3/3 paired successes for pick, 3/3 for drawer and 0/3 for push. All initial-state restoration hashes matched. The six push failures were two hover timeouts and four push timeouts. The descriptive Wilson intervals for the paired proportions are wide, with 0.439–1.000 for 3/3 and 0.000–0.561 for 0/3. The seeds are procedural and shared across skills.

Later push development runs used new seeds and changed the controller or alternate region. The v5 development run achieved 3/4 individual episodes and v6 achieved 1/4. These exploratory outcomes do not replace the frozen result. Earlier failures and all development versions remain in the run directory.

Three actual camera frames were also captured separately for a text-generation diagnostic. They are initial views, not VLA rollouts. See [the S2 review](CROSS_SKILL_S2_REPORT.md).
