# Stage 2 policy artifacts

The [v0.8.2-ablation release](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/tag/v0.8.2-ablation) contains the project-trained Stage 2 components and the replicated Stage 1 baseline sidecars. The [Stage 2 manifest](runs/stage2_policy_exports_001.json) and [baseline manifest](runs/stage2_baseline_exports_001.json) give archive and individual checkpoint SHA-256 values.

The Stage 2 archive contains three seeds each for the grounded controller and readouts, the tool-span readouts, the relative controller and the pretrained-text readout. The baseline archive contains latent, text and structured waypoint policies for seeds 19 and 31. The original seed 7 sidecars remain in the [Stage 1 archive](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/download/v0.6-comparison/ACAA-stage1-policies.zip).

Verify archive hashes against the manifests before extraction. Check each extracted checkpoint against its manifest. Load trusted project artifacts with `torch.load(path, map_location="cpu", weights_only=True)`. The baseline sidecars can be loaded strictly into `WaypointPolicy(**checkpoint["config"])`. The Stage 2 evaluation scripts load the component state dictionaries by their named keys.

The archives exclude Fast-RUA weights, simulator assets and demonstrations. Acquire external assets under their own terms. The original training checkpoint hashes in run records can differ from inference-sidecar hashes because optimizer state was removed. The baseline export verifies strict loading and identical CPU probe outputs.

~~~bash
python scripts/stage2_export_policies.py \
  --grounded outputs/stage2_train_grounded_001 --anchored outputs/stage2_anchored_train_001 \
  --relative outputs/stage2_relative_train_002 --text outputs/stage2_text_readouts_001 \
  --output outputs/ACAA-stage2-policies.zip --manifest outputs/stage2_policy_exports_001.json
python scripts/stage2_export_baselines.py --root outputs \
  --output outputs/ACAA-stage2-baselines.zip --manifest outputs/stage2_baseline_exports_001.json
~~~

Use new output paths when repeating an export. Project-wide licensing remains subject to the existing repository decision.
