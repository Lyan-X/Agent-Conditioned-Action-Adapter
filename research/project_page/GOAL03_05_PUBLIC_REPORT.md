# Goals 03–05 · Public research summary

This report summarizes the authorized, non-sealed development evidence used by the
project page. It does not release raw trajectories, model weights, private
Residual implementation details or the formal holdout set.

## Native and language baselines

The pinned OpenVLA-OFT joint checkpoint was evaluated on ten LIBERO-Spatial tasks
with two official initial states each. The official evaluator (B0) and the
integrated loop (B1) each succeeded in 19/20 episodes. The 20 paired numeric
traces matched at absolute tolerance 1e-6. Both timed out on the same case.

In the language-format study, the raw Fast-RUA output scored 1/20 and the
post-hoc syntax-normalized output scored 19/20. The normalization handles
formatting and cannot correct semantic errors. These results concern the pinned
models and exposed development settings. The official prompt template appends a
question mark. A recorded symbolic input contains a terminal period before that
question mark. The [prompt audit](../../docs/data/prompt_audit.json) contains
actual strings and token IDs from two different inputs. Their suffixes illustrate
formatting and do not form a controlled same-text comparison.

The displayed drawer video is a post-hoc selected, successful C5 development
replay using normalized language. It is excluded from the study statistics.

## Paired expert benchmark

Four development layouts each contain two legal orders and two successful
scripted expert demonstrations. The paired initial RGB, wrist image, proprioception
and simulator state fingerprints match. Two layouts and four demonstrations are
assigned to training, with the same counts in development validation. Layouts were
selected for feasibility and already exposed. Cross-project exposure was not fully
audited. Formal held-out test data remain sealed.

The nested 32, 128 and 512 eight-step windows contain 16, 64 and 242 same-time
pairs respectively. The 512 configuration also has 28 windows without a
same-time partner. The training trajectories contain 610 distinct action steps,
582 stride-one windows and 75 non-overlapping eight-step blocks. These windows
are highly correlated. Only the initial observations are guaranteed identical.

For one visible-plate layout, full human instructions achieved 1/2 individual
successes and 0/1 paired successes with the native OpenVLA-OFT. Both runs first
lifted bowl A. This is a single diagnostic layout, not a general performance
estimate.

## Exploratory capability limits

Seventeen distinct human-language physical conditions across four shared seed
blocks produced 1/6 exclusive successes for pick-and-place, 5/5 for drawer opening
and 0/6 for pushing. Conditions were selected for diagnosis. A physical record can
map to multiple logical benchmark rows and must not be counted repeatedly. The
scripted expert also failed the strict push completion check in eight historical
attempts. The push limitation cannot be attributed to the VLA alone.

The benchmark defines C1–C6 for explicit tools, tool composition, history,
instruction changes, history plus tools, and irrelevant context. Physical
validation covers selected conditions only. Drawer closing, ordered execution
and the full set of context perturbations still require separate validation.
No matched Residual closed-loop comparison is claimed in this public summary.

## S2 limitations

The documented Fast-RUA tool-format intervention improved strict tool-chain
compliance on fixed development inputs, while complete symbolic text fell from
42/48 to 32/48. The semantic review was post hoc and inputs shared images and
templates. Tool-call compliance does not establish successful robot execution.

The [evidence index](EVIDENCE_INDEX.md) describes the source records and
[media manifest](MEDIA_MANIFEST.json) identifies the public recordings.
