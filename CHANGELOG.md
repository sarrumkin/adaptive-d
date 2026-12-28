# Adaptive DSpark version history

Each version records a change in how the drafter makes decisions. The numbers were assigned retrospectively. The workloads and draft widths changed between generations, so the results do not form a speed ranking.

- [v2.1 · Dynamic Verification](versions/v2.1/README.md) uses the selected head’s probabilities to set verification length. Its experimental LFM runtime is on the separate branch `release/v2.1`.
- [v2.0 · Learned Routing](versions/v2.0/README.md) chooses one of five resident heads every round. The default uses K4 and L4.
- [v1.2 · Multidomain Routing](versions/v1.2/README.md) added Spanish, quote handling and a fallback for unsupported formats.
- [v1.1 · Task Routing](versions/v1.1/README.md) added task type and a Python head.
- [v1.0 · Language Routing](versions/v1.0/README.md) chose English or Russian once per request.

## v2.0 on Qwen3-1.7B

The [Qwen implementation](src/qwen/) uses the same retention objective as LFM, with a new tokenizer, vocabulary lists, training examples, prices and weights. [Dataset preparation](evaluation/data/README.md) records the source differences. The [paired evaluation](evaluation/protocol.md) tests fixed, once-per-answer and per-round choices with the same K4/L4 engine. L2 remains available as a fixed verification limit.

## Historical evidence

The [original run index](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/adaptive-dspark/CHANGELOG.md) links the protocols, code revisions and measurements. The version notes report those measurements. The standalone build has been checked for behavioral parity on a fixed prompt.

For v2, decode TPS divides the total output tokens after the first token of each response, including subsequent EOS, by total server decode seconds. It excludes loading and warm-up. The runs used one active request on an Apple M1 Pro. End-to-end response time includes prompt processing.

To inspect the local research snapshot in a separate directory, run `git worktree add --detach ../dspark-research research-archive`. The earlier Qwen3 study is on `archive/qwen3`. The current measured transfer is recorded on `research/qwen-retention`.
