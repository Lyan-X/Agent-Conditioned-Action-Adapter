# Representation probes

Frozen Fast-RUA states were pooled over the tool return or final prompt positions at layers 8, 16, 24 and 32, individually and together. Ridge, logistic and small MLP probes used Task 0 training scenes only. Normalization was fitted on training data. Complete pairs stay together. The test image hash check found no overlap with training images. Random features and shuffled training labels provide controls.

For the multi-layer final-token logistic probe trained on tool contexts, relative descriptor accuracy was 40/40 on Task 0 tool test, 40/40 on Task 1 tool diagnostic test and 40/40 on the Task 0 metadata variant. Physical bowl identity accuracy was 40/40, 30/40 and 40/40 respectively. The history-trained probe gave the same counts on the corresponding history groups. The Task 1 identity interval from scene bootstrap was 0.55–0.95. The relative descriptor is explicitly present in the context, which limits what perfect decoding establishes.

The complete [probe results](runs/stage2_probes_20261217_001.json) include layer, token, method, cross-family, shuffled-label and random-feature comparisons. Bootstrap intervals resample scene means and can be degenerate for perfect accuracy. One probe seed was used. These results establish accessible information under this protocol, and leave policy utilization and complex reasoning transfer open.
