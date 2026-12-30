# Experiment protocols

These documents record the choices made before each experiment. They distinguish the registered comparisons from the paper’s additional analyses.

| Study | Registered comparison | Results |
|---|---|---|
| [DSpark on Qwen](dspark.md) | Adaptive routing vs. the best fixed vocabulary selected on calibration, 120 prompts | [Original study](../../results/dspark/README.md) |
| [DFlash2 on Qwen](dflash2.md) | Adaptive-DFlash2 vs. its best fixed vocabulary, 120 prompts. Both adaptive drafters ran together. | [Joint study](../../results/dflash2/README.md) |
| [HumanEval on Qwen](humaneval-qwen.md) | Adaptive-DSpark vs. FR32, 134 held-out tasks | [Qwen tables](../../results/humaneval/qwen/README.md) |
| [HumanEval on LFM](humaneval-lfm.md) | Adaptive-DSpark vs. Full, 147 held-out tasks | [LFM tables](../../results/humaneval/lfm/README.md) |

The paper reports 108 prompts for the mixed workload and all 164 tasks for HumanEval. The [results guide](../../results/README.md) explains how those sets relate to the registered analyses.

## Provenance

The four Markdown files are English translations. [originals.zip](originals.zip) preserves the exact Russian texts identified by `protocol_sha256` at measurement time. Archive members have the same filenames as their translations. Links and paths in those original records refer to the study revisions.

[The verifier](../design.py) hashes the uncompressed original bytes. Compare those digests with the [DSpark lock](../../results/dspark/locked.json), [DFlash2 lock](../../artifacts/Qwen3-1.7B/dflash2/locked.json), [Qwen HumanEval record](../../results/humaneval/qwen/provenance.json) and [LFM HumanEval record](../../results/humaneval/lfm/provenance.json). New repetitions using these protocols retain the same registered reference.
