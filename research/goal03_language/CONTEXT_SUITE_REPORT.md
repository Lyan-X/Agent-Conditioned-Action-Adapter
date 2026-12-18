# Candidate context suite

The [candidate manifest](CONTEXT_SUITE_CANDIDATES.json) is a symbolic development artifact. It contains eight families, four shared development seeds per family and two counterfactual variants per seed. The 32 pairs reuse layouts across families and do not represent 32 independent physical scenes. No camera, simulator, Agent or VLA is run by this generator.

| Family | Distinguishing information |
|---|---|
| C1 | Direct order target |
| C2 | Direct order destination |
| C3 | Product and destination lookup |
| C4 | Order, rule, product and destination lookup |
| C5 | Earlier instruction |
| C6 | Target correction with destination retained |
| C7 | Ordered carrying-height interval |
| C8 | Historical route selection and a tool-provided exclusion rectangle |

The paired variants share the symbolic scene and final instruction while their required goals differ. The deterministic resolver records its ordered tool calls. The full manifest includes answers, seeds and traces for auditing and must never be provided as an Agent prompt. Only the visible scene, dialogue, final instruction and permitted tool responses belong in the model interface.

`score_trajectory` checks the first lifted object, stable placement, and supplied carrying samples. Height is the sampled end-effector z coordinate in meters. The exclusion rectangle is expressed as x-min, x-max, y-min, y-max in the same scene frame. Sampled checks can miss violations between samples. Real deployment needs a calibrated coordinate frame, dense phase-aware traces, reachable paths, a native success predicate, and independent paired expert validation.

The first C8 draft omitted the target and destination from its visible history while the resolver assumed them. It was rejected before publication. The corrected fixture includes both in the history. No formal holdout was opened. The candidate seeds have not been cleared against the complete historical exclusion inventory. No physical feasibility or policy performance is claimed.

## Language baselines

The [deterministic T output](CONTEXT_T_BASELINE.json) round-trips all 64 symbolic cases through a complete text renderer. The [real S2 diagnostic](CONTEXT_S2_REPORT.md) covers one shared seed and both prompts. It exposes omissions of numeric process constraints. These results contain no visual grounding or robot execution evidence.

## Physical process feasibility

A separate [privileged CPU probe](PROCESS_CPU_REPORT.md) measured height and route constraints at each control step on derived pick-and-place scenes. The original height cases passed 4/4 and route cases 2/4. A waypoint tolerance intervention passed 4/4 on the observed seeds and 2/4 on new development seeds. The symbolic suite and the physical probe use different object names and height definitions. A mapping and independent validation are still needed.
