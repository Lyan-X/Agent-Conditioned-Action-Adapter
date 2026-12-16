# Policy artifacts

The training checkpoints contain a learned waypoint policy and optimizer state. The frozen Fast-RUA backbone is loaded separately. The [exporter](../scripts/export_policies.py) removes optimizer state and retains the policy configuration, vocabulary, seed and selected epoch. It loads each export strictly and checks identical CPU probe outputs against the original checkpoint. Export hashes differ from the training checkpoint hashes used in the evaluation reports.

Use the following command with the actual training checkpoint paths. The output directory must be new.

    python scripts/export_policies.py \
      --checkpoint current=outputs/waypoints/current/best.pt \
        subgoal=outputs/subgoal/subgoal/best.pt \
        text=outputs/waypoints/text/best.pt \
        structured=outputs/waypoints/structured/best.pt \
        latent=outputs/waypoints/latent/best.pt \
        latent_last=outputs/last/latent_last/best.pt \
        generated=outputs/generated/generated/best.pt \
      --output outputs/policy_exports

Each export manifest records the original and exported SHA-256, configuration, parameter count and strict-load verification. To load a policy, construct `WaypointPolicy(**checkpoint["config"])` and apply `load_state_dict(checkpoint["model"], strict=True)`. Use `torch.load(path, map_location="cpu", weights_only=True)`. The policy requires the corresponding context and current observation. The latent arms also require separately acquired Fast-RUA features.

The exports contain no backbone weights, raw demonstrations or simulator assets. Third-party assets remain subject to their respective terms. No project-wide license is asserted here.

## Published Stage 1 archive

[Download the seven inference sidecars](https://github.com/Lyan-X/Agent-Conditioned-Action-Adapter/releases/download/v0.6-comparison/ACAA-stage1-policies.zip) from the v0.6 comparison release. The archive SHA-256 is `17aa44322334d933688afe2db1e42f2385df0f08b117d4d793c9fbef7042123e`. Its internal manifest and the [public export record](runs/STAGE1_policy_exports.json) list individual hashes. The archive contains only project-trained policies and their manifest. Acquire the frozen agent separately under its terms.
