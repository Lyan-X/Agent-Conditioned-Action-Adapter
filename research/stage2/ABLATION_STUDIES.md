# Ablation studies

Plan matched comparisons for each selected component and report training seeds, parameters, compute, context access and controller settings. Include a shared guard, no guard and a learned release condition where feasible. Preserve negative results.


## 2026-12-17 · Planned matched comparisons

The primary ablation compares the clean and paired-consistency context readouts with the same visual detector and learned controller for seeds 7, 19 and 31. The frozen text-only pretrained encoder supplies a further matched readout baseline. Compare each with the frozen Stage 1 interfaces, whose architectures and training differ.

Evaluate the same checkpoints with and without the Release Guard. Compare the learned gripper prediction with the scripted waypoint control. Report target selection and stable placement separately. The actual results will determine whether the consistency loss helps.
