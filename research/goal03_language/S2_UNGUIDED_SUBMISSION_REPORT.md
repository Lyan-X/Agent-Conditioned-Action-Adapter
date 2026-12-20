# Fast-RUA unprompted tool submission comparison

## Question and design

Does the existing Fast-RUA system reliably discover the required registered lookup tools when the system prompt does not name them? The locked [protocol](S2_UNGUIDED_SUBMISSION_PROTOCOL_001.json) compares the existing prompt-guided run with an unprompted run. Both register the same text-only submission tool and the same task tools. The guided prompt names the order lookup and, for C3, the product and destination lookups. The intervention changes that prompt guidance as a bundle.

The 48 matched cases use four previously exposed images, C1/C3/C5, two goal variants and G/G+ prompts. Both runs use the same checkpoint, greedy decoding, five-turn limit and 192 new tokens per turn. This is an exploratory S2 text and tool evaluation. There are no trained S1 rollouts in this comparison.

## Results

| Metric | Guided | Unguided |
| --- | ---: | ---: |
| Completed response | 44/48 | 20/48 |
| Clean required tool trace | 26/48 | 16/48 |
| Any tool error | 14/48 | 28/48 |
| Strictly complete text | 15/48 | 2/48 |
| Strict text and clean trace | 11/48 | 2/48 |
| At least one valid lookup | 32/48 | 0/48 |

C1 completion was 12/16 versus 4/16, C3 was 16/16 versus 0/16, and C5 was 16/16 in both conditions. C5 does not require a lookup. The unguided run recorded 126 unknown-key errors and 14 unregistered-tool errors. A completed response can still contain an incorrect or ambiguous target.

Across matched cases, completion had 25 losses and one gain from guided to unguided. Clean traces had ten losses and no gains. Strict text had 13 losses and no gains. The [derived results](S2_UNGUIDED_SUBMISSION_RESULTS_002.json) include group counts, transitions and descriptive image-block resampling intervals. Strict text uses the existing reviewed text/reference labels. Four previously unlabelled generic bowl instructions were classified as ambiguous because they omit the near/far distinction.

## Interpretation and limitations

The results support a practical dependence on explicit tool-name guidance for these fixed lookup tasks. They do not establish that the agent cannot discover tools in other settings or that guidance improves robot success. The four images and templates are reused, G/G+ and variants are dependent, and text annotation is post hoc. The four-block intervals are descriptive and exclude model-seed and S1 uncertainty. The guidance also changes prompt content, so individual causes within the prompt remain unresolved.

The unguided model used 224.18 seconds of generation time and 16.71 seconds to load. These values exclude other overhead and are not a controlled latency comparison. The GPU was released after the run. A first launch failed before model execution due to Windows SSH quoting; its [failure record](S2_UNGUIDED_SUBMISSION_FAILURE_001.json) and empty output are preserved.

## Evidence and reproduction

- [Guided raw run](runs/g03_20261218_172225_s2_extended_pilot.jsonl)
- [Unguided raw run](runs/g03_20261220_unguided_submit_002.jsonl)
- [Reviewed text labels](LANGUAGE_DIAGNOSTICS.json)
- [Offline report implementation](../../src/acaa_goal03/unguided_submission_report.py)

From the repository root, with Python and the source directory on the import path, run

~~~text
python -B -m acaa_goal03.unguided_submission_report --verify research/goal03_language/S2_UNGUIDED_SUBMISSION_RESULTS_002.json
~~~

The verifier checks the locked source fingerprints, checkpoint metadata, image pairing and raw comparison hash. A new live run needs fresh output paths, an authorized idle GPU and the applicable resource checks. The native OpenVLA-OFT evaluation remains unrun.

The byte-preserving Git attribute retains the streamed raw run. Derived revision 002 fingerprints the reviewed label file with LF line endings for cross-platform verification. Revision 001 remains available as originally recorded.
