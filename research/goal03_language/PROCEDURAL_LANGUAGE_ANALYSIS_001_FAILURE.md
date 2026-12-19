# Destination screen analysis failure

The first analysis used an over-escaped regular expression and omitted "to the plate". Its destination counts are invalid. The raw model output was unchanged. The original analysis is retained in `PROCEDURAL_LANGUAGE_DIAG_ANALYSIS_001_FAILURE.json`. Corrected screening is in `PROCEDURAL_LANGUAGE_DIAG_RESULTS_002.json`, with separate manual review and tests. The other counts in the failed file should be recomputed from the raw run.
