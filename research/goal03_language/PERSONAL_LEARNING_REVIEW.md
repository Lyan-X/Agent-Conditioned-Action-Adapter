# Personal Learning Review

## Knowledge to review

- The same initial observation can require different actions when tool results or history change.
- A language model's correct target description can still be difficult for a pretrained VLA to execute.
- A paired success requires both alternative goals to succeed in the same layout.
- An internal representation can be decodable without being used by the action policy.
- A cold pipeline measurement includes loading and process overhead.

## Core source files

- [OpenVLA bridge](../../src/acaa_goal03/openvla_bridge.py)
- [Context replay](../../src/acaa_goal03/context_runtime.py)
- [Language normalization](../../src/acaa_goal03/standard_language_normalization.py)
- [Paired analysis](../../src/acaa_goal03/context_analysis.py)

## Interview questions

1. Why do two target variants share a scene and how does that affect uncertainty?
2. Which comparison separates tool access from language formatting?
3. Why can 19/20 standard successes coexist with poor alternative-target results?
4. What evidence would establish causal use of hidden states?

## Independent practice

Recompute the G+ to GN+ paired difference from the saved traces, then group the outcomes by layout. Explain why a bootstrap over four layouts has limited precision.
