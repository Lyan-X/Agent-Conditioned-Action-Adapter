# Knowledge Insulation — action experts and backbone transfer

**Source:** Driess et al., *Knowledge Insulating Vision-Language-Action Models: Train Fast, Run Fast, Generalize Better*, arXiv:2505.23705v1 (2025-05-29).

The paper studies continuous diffusion/flow action experts and reports that naively adding them can harm training speed and transfer of pretrained VLM knowledge. Its proposed insulation mechanism is relevant because a frozen encoder may preserve the model's general knowledge while constraining policy adaptation; frozen features are not automatically sufficient for control.

ACAA should compare a frozen agent backbone first for attribution and compute, then decide from validation evidence whether selective or full tuning is needed. Track language/VQA or tool-call retention alongside action results when the backbone is tuned. This work is not a RUA memory-conditioning precedent but is a training-design control.

Source: https://arxiv.org/abs/2505.23705
