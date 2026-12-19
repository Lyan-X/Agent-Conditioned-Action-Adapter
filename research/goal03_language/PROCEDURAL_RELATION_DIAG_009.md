# Retained procedural relation diagnosis

The original capture retained four layouts and accepted three physical pairs. Task 6 was rejected before any S2 generation because the native initial predicate for `akita_black_bowl_1` was false after stabilization. No layout was replaced.

The post-failure replay restored all four saved states and ran ten dummy steps. For tasks 3, 5 and 7 both target initial relations were true after stabilization. Their stabilized-state hashes matched the original captures. For task 6 the first relation remained false and the second was true. Before stabilization both were false. The first bowl position moved from approximately (0.11609, -0.06650, 0.97000) to (0.11610, -0.06654, 0.89840). The reported predicate is the native simulator result. This replay does not establish the cause of the failed region check.

See the raw capture and diagnosis under `figures/procedural_context_008` and `figures/procedural_relation_diag_009`. The latter image is diagnostic only. The original registered paired S2 study remains unexecuted because its validity gate failed. A separately registered language-only diagnostic retains all four images and labels physical validity explicitly.
