# Procedural loop and public scene-template audit

## B0/B1 engineering check

The [successful run](OFT_LOOP_INTEGRATION_002.json) executes the pinned upstream episode function and the thin loop in the same real procedural LIBERO scene. A deterministic untrained action function supplied eight-action chunks. Both loops used real two-view observations, ten stabilization steps and sixteen policy steps. The first observation, first block, two query observations and all 26 executed trace steps matched. Both timed out under the deliberately short horizon.

The image resize used an OpenCV substitute for the upstream TensorFlow pipeline. The test loaded no pretrained VLA and opened no official initial-state assets. It verifies loop wiring with this substitute, including action processing and real simulation resets. It cannot establish official preprocessing parity or VLA performance.

The first attempt stopped because the synthetic configuration omitted `use_film`. The next run supplied the field and used fresh paths. The first failure is retained in [the failure record](OFT_LOOP_INTEGRATION_001_FAILURE.json).

## Public scene templates

The [template audit](SCENE_TEMPLATE_AUDIT.json) compares Stage 2 public task IDs 0, 1, 2 and 8 with Goal 03 candidate IDs 3, 5, 6, 7 and 9 using the pinned public LIBERO source. All 20 pairs share the domain, regions, fixtures and objects sections. None share the entire normalized initial-relation section.

This comparison does not establish independence of realized poses or camera images. The Stage 2 installation revision was not independently verified in this audit. The Goal 03 physical diagnostics used procedural seeds. No official held-out initial states or separate-project private inventory were opened.

Before a formal evaluation, compare authorized exclusion fingerprints for historical and separate-project states, layouts and images, and verify paired expert feasibility. The formal set remains sealed until those checks and the protocol lock pass.

## Reproduction

~~~powershell
& $Python -B -m acaa_goal03.scene_template_audit --libero-source $Libero --registry research/goal03_language/candidate_registry.json --output .tmp/goal03-scene-audit-new.json
& $SimPython -B -m acaa_goal03.oft_loop_integration --upstream $OFT --libero-source $Libero --config-dir .tmp/goal03-loop-config-new --output .tmp/goal03-loop-new.json
~~~

The loop check requires the isolated simulator environment and working local offscreen rendering. Use fresh paths and keep all caches on D:.
