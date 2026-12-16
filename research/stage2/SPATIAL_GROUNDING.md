# Spatial grounding

Live audits verified the relative near/far labels by XY distance to the plate across both tasks. Task 0 target origins occupied x from -0.193 to -0.044 m and y from 0.184 to 0.335 m. Task 1 expanded to x from -0.195 to 0.144 m and y from -0.085 to 0.334 m. Task 1 therefore tests positions outside the Stage 1 training layout.

The [first-waypoint diagnostic](FAILURE_ATTRIBUTION.md) compares predicted goals with the intended and alternate approach goals. Its mean predictions remain near the Task 0 region. A nearest-target score can be misleading when both objects are far from the prediction.

Planned interventions independently vary target identity, object positions, plate position, camera and robot start. Verify physics, target labels and expert reachability after each intervention. A swap of two visually identical bowl identities alone cannot test spatial grounding. Record the effect of changed geometry and of changed context separately.
