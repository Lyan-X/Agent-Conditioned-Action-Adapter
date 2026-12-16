# Negative and null results

This ledger retains failed runs and the claims they constrain.

## 2026-12-16 · G1 compatibility diagnostics

An initial import required an uninstalled optional vision dependency. A subsequent attempt exposed a message-format mismatch in the multimodal processor. The gate now reads the pinned native tool declaration and normalizes message content for the processor. The passing run is [G1_20261216_008](runs/G1_20261216_008.json). These are engineering failures.

## 2026-12-16 · Scripted expert diagnostics

Initial scripted grasp attempts on the LIBERO-Spatial scene failed to move the intended object to the destination. The first attempt used object positions before physics stabilization. Later attempts remained sensitive to grasp height and contact. These trials provide no evidence about learned ACAA policy performance. Subsequent demonstrations must pass the task predicate before being used for training.

Record future negative findings with the run, sample size, exact conditions, outcome and the claim they constrain.

## 2026-12-16 · Closed-loop pilot

G6pilot_20261216 evaluated four interfaces on one held-out scene, two targets and two context families. All 16 episodes failed under eight-step replanning. This small pilot cannot rank the interfaces. The offline validation losses in G5 did not predict successful execution. The next diagnostic examines per-step traces and replanning frequency.

## 2026-12-16 · G7 release failure

The unguarded latent waypoint policy failed all four validation episodes in one scene. The predicted gripper command changed from open to closed and remained closed through step 180. The final position was near the plate. A shared release guard was then evaluated under a stricter ten-check stability condition. [Pilot reports](runs/G7_20261216_pilots.json).

## 2026-12-16 · G8 expert attrition

Four of 48 task-1 expert trajectories failed during transfer. They remain in the audit. The paired evaluation excludes scenes without both successful expert assignments. [Benchmark audit](runs/G8_G9_20261216_summary.json).

## 2026-12-16 · G11 report failure and latency

G11_001 failed at report assembly after the live trials. G11_002 corrected the regression field access and repeated the measurement. The latent route was slower than full text in this implementation. The comparison uses a deterministic textual subgoal, a full replay for latent states and ten trials per interface. [Timing report](runs/G11_20261216_002_interfaces.json).
