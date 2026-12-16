# Causal interventions

Start with real paired context swaps. Compare layer and token-span interventions with matched random controls. Check whether interventions create out-of-distribution activations. Interpret action differences against the correct target and expert actions.


## 2026-12-17 · Paired interventions on the frozen policy

The CPU evaluation in `runs/stage2_causal_t{0,1}_001.json` records first-waypoint responses to full, layer and token interventions. Each context family contains 40 assignments from 20 scenes. The following Task 0 tool results count predictions nearer the intended target.

| Intervention | Correct nearest target | Mean waypoint change |
|---|---:|---:|
| Normal | 40/40 | 0.0000 m |
| Full paired swap | 0/40 | 0.1701 m |
| Layer 32 swap | 0/40 | 0.1700 m |
| Layer 8, 16 or 24 swap | 40/40 each | below 0.0002 m |
| Tool span swap | 20/40 | 0.1029 m |
| Final span swap | 20/40 | 0.0823 m |
| Random token swap | 16/40 | 0.1024 m |
| Tool span mask | 40/40 | 0.0258 m |
| Final span mask | 40/40 | 0.0145 m |

These interventions demonstrate dependence of the frozen policy on the paired context, with a strong effect in the last selected layer. Partial swaps and masks may be off distribution. The Task 1 normal and swapped predictions were both near the correct target in 20/40 cases, with large mean errors. Nearest-target counts alone do not establish successful grounding.
