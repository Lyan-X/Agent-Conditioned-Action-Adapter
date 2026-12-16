# Oracle experiments

Compare current-only, full text, structured and latent routes with identity, pixel, 3D position and expert waypoint information. The structured descriptor may already encode relative identity, so audit equivalence before adding a condition. Oracle inputs are evaluator-only diagnostics. Record whether a new policy must be trained and keep the controller fixed where possible.
# Oracle experiments

The planned ladder holds the learned controller fixed while varying the information supplied at the initial observation. Oracle identity provides the correct relative descriptor to the learned visual detector. Oracle pixel provides the true image-space centers and uses the calibrated table plane. Oracle position supplies the true initial target and plate positions.

Oracle waypoint uses the Stage 1 scripted expert phase schedule and the same Cartesian action conversion. It changes the execution rule. Compare guard and no-guard conditions and report approach, lift, transport, release and stable placement. Pixel and position can be nearly equivalent under the fixed-camera plane model.

The structured Stage 1 interface already supplies the relative descriptor. The grounded identity condition adds a visual detector and privileged keypoint supervision. These differences must be reported when interpreting the comparison.
