# Negative and null results

No comparative ACAA manipulation result has been established.

## 2026-12-16 · G1 compatibility diagnostics

An initial import required an uninstalled optional vision dependency. A subsequent attempt exposed a message-format mismatch in the multimodal processor. The gate now reads the pinned native tool declaration and normalizes message content for the processor. The passing run is [G1_20261216_008](runs/G1_20261216_008.json). These are engineering failures.

## 2026-12-16 · Scripted expert diagnostics

Initial scripted grasp attempts on the LIBERO-Spatial scene failed to move the intended object to the destination. The first attempt used object positions before physics stabilization. Later attempts remained sensitive to grasp height and contact. These trials provide no evidence about learned ACAA policy performance. Subsequent demonstrations must pass the task predicate before being used for training.

Record future negative findings with the run, sample size, exact conditions, outcome and the claim they constrain.

## 2026-12-16 · Closed-loop pilot

G6pilot_20261216 evaluated four interfaces on one held-out scene, two targets and two context families. All 16 episodes failed under eight-step replanning. This small pilot cannot rank the interfaces. The offline validation losses in G5 did not predict successful execution. The next diagnostic examines per-step traces and replanning frequency.
