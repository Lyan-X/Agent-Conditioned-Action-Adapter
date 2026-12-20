# Development context protocol

## Scope

The four registered development layouts are `(3,0), (5,0), (6,0), (7,0)` from the [candidate registry](candidate_registry.json). Each has two language and goal variants with the same physical definition. C1 uses an order field, C3 composes tool lookups, and C5 uses a history update. The initial observations must match within each pair. These scenes are exposed development data. They cannot support an independent holdout claim.

The registered evaluation layout identifiers remain excluded. Their simulator states are not opened by the development entry. Cross-project physical equivalence and complete state inventories are unverified. A future locked evaluation still requires the complete [exclusion provenance](EXCLUSION_PROVENANCE.md) and paired expert feasibility evidence.

## Execution

1. Generate the candidate BDDL files with the pinned [builder](../../src/acaa_goal03/libero_cases.py) and verify their registry hashes. Create the exclusion object with `development_exclusions()` in [the development module](../../src/acaa_goal03/development_context.py).
2. Run [the development OpenVLA entry](../../src/acaa_goal03/verified_development_openvla.py) with arm CAPTURE and fresh output, overlay and capture directories. It records matched initial observations, relation audits and image hashes. It checks the same storage and physical GPU gates as native evaluation.
3. Run [the development S2 entry](../../src/acaa_goal03/verified_development_s2.py) against the captured manifest and images with the pinned Fast-RUA checkpoint. G and G+ use unedited real generation with the normal and constraint-preserving prompts. Preserve all tool failures.
4. Run U, F, T, C, G and G+ in fresh OpenVLA runs. U sees the current instruction, F the correct complete reference, T the deterministic tool rendering, C the full recorded context, and G/G+ the actual generated language. Compare paired outcomes, wrong-target events and failures. F and T can coincide when the tool result fully specifies the target.

All outputs use new paths. The development entry rejects locked manifests and locked evidence. It changes no historical bridge code. The NVIDIA mapping and storage guards remain active. Report each arm's information access and tool trace before attributing differences to the architecture.