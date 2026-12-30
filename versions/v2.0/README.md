# v2.0 · Learned Routing

**Default DSpark version.** A [trained network](../../docs/training.md) selects one of five vocabularies before every draft. DSpark proposes four tokens. The target checks up to four by default (`l4`) or up to two (`l2`).

## Transfer to Qwen3-1.7B

Across two passes on [108 prompts](../../results/dspark/subset.md), **Adaptive-DSpark reached 98.37 tokens/s vs. 93.12 for FR32** (+5.64%, 95% CI +4.29% to +6.94%). FR32 led the five fixed vocabularies on calibration. Choosing among three 8,192-token lists reached 91.84 tokens/s vs. 82.28 for Python, the best fixed list of this width.

The n-gram baseline reached 96.65 tokens/s. The difference in favor of Adaptive-DSpark was 1.78% (95% CI −1.90% to +5.82%). We set aside 12 Spanish-to-German translations after inspecting the results because there was no dedicated German vocabulary. On the [original 120 prompts](../../results/dspark/measurements.md), Adaptive-DSpark outperformed FR32 by 4.86%.

Qwen and LFM used different prompts and selected different controls on calibration. Each gain applies to its own workload. The [Qwen implementation](../../src/Qwen3-1.7B/router/qrouter.cpp) uses the same five vocabulary types, retention loss and decision rule as LFM v2.0. We trained on Qwen states and calibrated costs for the new model pair. [Label changes](../../docs/training.md) · [Later measurements](../../results/README.md)

## Original LFM2.5-2.6B study

Over two passes on 120 translation, QA, math and code prompts with L4, Adaptive-DSpark reached **73.59 vs. 71.31 decode tokens/s (+3.20%, 95% CI +1.59% to +4.74%)**. The reference was Full in the same engine, the fastest of five constant heads on calibration.

- Adaptive-DSpark won 11 of 12 blocks. Throughput rose by 5.21% on translation and 5.16% on code. It fell by 1.70% on math.
- The router switched 4,076 times in 214 of 240 responses.
- All 240 responses matched stock DSpark. Two passes of one task differed from greedy AR in token IDs. Stop reasons always matched.

## Why revisit the decision?

On eight long Russian prompts without code, the router reached **65.19 vs. 61.85 tokens/s (+5.39%)** at L4 when compared with keeping its first decision for the entire response. Fixed Russian reached 62.27. Both controls were faster on the story-writing prompt.

At L2, the router reached 71.13 tokens/s. We tested fixed-vocabulary controls only at L4 on these prompts.

[All versions](../../README.md#versions) · [LFM router](../../src/LFM2.5-2.6B/router/live-k4.cpp) · [Next, choosing a verification length](../v2.1/README.md)

[Original release notes, code and measurements](https://github.com/sarrumkin/adaptive-dspark/blob/research-archive/experiments/adaptive-dspark/versions/v2.0/README.md)
