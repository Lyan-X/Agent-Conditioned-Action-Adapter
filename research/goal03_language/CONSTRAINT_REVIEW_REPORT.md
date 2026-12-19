# One-pass language constraint review

## Scope and protocol

The [registered protocol](CONSTRAINT_REVIEW_PROTOCOL_001.json) fixes one additional language generation for all 16 previously observed G++ drafts from C7 and C8. The review sees the original tool transcript and draft, then asks for numeric endpoints or rectangle coordinates with units and axis labels. It receives no reference answer. The same pinned Fast-RUA-4B-SFT, bfloat16 and greedy decoding are used. The existing tool trace is reused. No new tool execution, robot rollout or sealed scene is involved.

This is an exploratory comparison on four shared symbolic seeds and two variants per family. G+ and G++ produced identical draft text in all 16 paired cases. The review adds compute and must be reported with that cost.

## Results

| Family | Original joint lexical screen | Review joint lexical screen | Numeric order matches | Explicit interval or XY labels |
|---|---:|---:|---:|---:|
| C7 height | 0/8 | 8/8 | 8/8 | 8/8 intervals |
| C8 route | 0/8 | 8/8 | 8/8 | 0/8 explicit XY labels |

All outputs mention the target and destination and include meters. The C8 outputs list the four values in the tool's order but omit the axis labels. The lexical screen cannot establish unambiguous rectangle interpretation. C7 provides explicit intervals. The [post-hoc semantic audit](CONSTRAINT_REVIEW_SEMANTICS_001.json) records the checks for each case. The [paired analysis](CONSTRAINT_REVIEW_RESULTS_001.json) retains wins and losses. The [raw run](runs/g03_20261219_134959_constraint_review_001.jsonl) contains the generated replies.

Eight replies were plain text and eight used the existing submission format. The runner accepted both without additional tool calls. Additional generation took 30.89 seconds in total, with 9,264 input and 744 output tokens. Loading took 5.61 seconds. Peak GPU memory and online S2+S1 latency were not measured. The [postflight](CONSTRAINT_REVIEW_POSTFLIGHT_001.json) records the selected GPU and filesystem snapshot after the run.

The result strengthens the language baseline and shows that the earlier omission can be reduced by an extra review on these templates. It does not establish general language fidelity, physical success or a hidden-state advantage. The deterministic tool renderer remains a separate baseline.

## Reproduction

Run python -B scripts/run_goal03_constraint_review.py --check-only to verify the locked inputs. Use --analyze <run.jsonl> --analysis-output <new.json> for a fresh paired analysis. The [semantic audit](../../scripts/audit_goal03_constraint_review_semantics.py) takes the run and a new output path. Execution requires the authorized server, existing checkpoint, project roots and one verified idle GPU. No new checkpoint is downloaded.
