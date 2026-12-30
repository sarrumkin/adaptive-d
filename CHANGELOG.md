# Adaptive D version history

## Adaptive Vocabulary Routing

The [paper](paper/main.pdf) covers both Adaptive-DSpark and Adaptive-DFlash2. The two Qwen drafters share a tokenizer and vocabulary lists, with a separate router and calibration for each. The [joint measurements](results/dflash2/README.md) include both drafters on the same prompts. The [HumanEval study](results/humaneval/README.md) records the separate DSpark runs on Qwen and LFM. Use the [measurement guide](paper/README.md#verify-the-numbers) to match each table to its inputs.

## Adaptive-DSpark releases

Each version records a change in how the drafter makes decisions. The numbers were assigned retrospectively. The workloads and draft widths changed between generations, so the results do not form a speed ranking.

- [v2.1 · Dynamic Verification](versions/v2.1/README.md) uses the selected head’s probabilities to set verification length. Its experimental LFM runtime is on the separate branch `release/v2.1`.
- [v2.0 · Learned Routing](versions/v2.0/README.md) chooses one of five resident heads every round. The default uses K4 and L4.
- [v1.2 · Multidomain Routing](versions/v1.2/README.md) added Spanish, quote handling and a fallback for unsupported formats.
- [v1.1 · Task Routing](versions/v1.1/README.md) added task type and a Python head.
- [v1.0 · Language Routing](versions/v1.0/README.md) chose English or Russian once per request.

## v2.0 on Qwen3-1.7B

The [Qwen implementation](src/Qwen3-1.7B/) uses the same retention objective as LFM, with a new tokenizer, vocabulary lists, training examples, prices and weights. [Dataset preparation](evaluation/data/README.md) records the source differences. The [paired evaluation](evaluation/protocols/dspark.md) tests fixed, once-per-answer and per-round choices with the same K4/L4 engine. L2 remains available as a fixed verification limit.

On the [108-prompt subset](results/dspark/subset.md), Round reached 98.37 decode tokens/s against 93.12 for FR32 (+5.64%) and 96.65 for n-gram (+1.78%, 95% CI −1.90% to +5.82%). Selecting among the three 8K heads improved throughput by 11.63% over the best fixed 8K head chosen on calibration.

We set aside 12 Spanish-to-German translations after reviewing the results. The [original 120-prompt comparison](results/dspark/measurements.md) measured a 4.86% gain over FR32. The [results overview](results/README.md) explains how the prompt mix affects the comparison with n-gram.

## Historical evidence

The [original run index](https://github.com/sarrumkin/adaptive-dspark/blob/research-archive/experiments/adaptive-dspark/CHANGELOG.md) links the protocols, code revisions and measurements. The version notes report those measurements. The standalone build has been checked for behavioral parity on a fixed prompt.

For v2, decode TPS divides the total output tokens after the first token of each response, including subsequent EOS, by total server decode seconds. It excludes loading and warm-up. The runs used one active request on an Apple M1 Pro. End-to-end response time includes prompt processing.

The development repository keeps the earlier studies on the `research-archive` tag and the `archive/qwen3` branch. The `research/qwen-retention` branch contains the original Qwen transfer. The standalone release includes the [measurements and manifests](results/dspark/runs.json) needed to audit the new results without these references.
