[Adaptive DSpark on Qwen3-1.7B](experiments/qwen3-retention/README.md) tests changing the vocabulary of one resident drafter. Round reached 90.53 decode tokens/s against 86.33 for the best fixed vocabulary selected on calibration. The n-gram baseline led the complete panel at 94.17 tokens/s.

The [Adaptive DSpark versions](experiments/adaptive-dspark/README.md) trace the move from one head per request to a learned choice each round. The [results](experiments/adaptive-dspark/docs/results.md) separate vocabulary selection from verification length. The [pruning guide](experiments/adaptive-dspark/docs/pruning.md) covers head preparation and the draft KV cache.

For work on draft vocabularies and the cost of switching heads, see [Adaptive-DSpark related work](experiments/adaptive-dspark/related-works.md).
