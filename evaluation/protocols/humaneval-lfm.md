# HumanEval Python on LFM2.5-2.6B Q8_0

[Protocol archive](README.md#provenance) · [Results](../../results/humaneval/lfm/README.md) · [Reproduction](../humaneval/README.md)

This protocol tests whether the benefit of choosing a vocabulary every round transfers to LFM. Freeze it before measurement. Finish [the Qwen run](humaneval-qwen.md) first, then run LFM on the same Mac. Keep the two models’ timings separate. Compare effects on the same tasks because tokenizers and response lengths differ.

## Conditions

Use the same 164 texts, fixed order, 16 blocks, two passes, greedy decoding, seed 42, 128-token cap, EOS and disabled thinking. Use 2,048 context positions and LFM’s own template with one BOS and a closed thinking block as in [scripts/run.py](../../scripts/run.py). Check prompt texts against the [shared index](../humaneval/panel.tsv). Before generating any response, create a separate LFM input-token index and verify lengths and SHA-256 digests in each series. Exclude a warm-up of up to 24 tokens and one calibration task used to check all methods.

LFM uses [LFM2.5-2.6B-DSpark Q8_0](https://huggingface.co/LiquidAI/LFM2.5-2.6B-DSpark-GGUF) and the [epoch 4 router weights and costs from v2.0](../../artifacts/LFM2.5-2.6B/router/model.json). All eight modes share one llama.cpp b11201 build with Metal, batches of 64, one slot and the same thread settings as previous LFM studies. Within an isolated checkout, a [patch](../humaneval/lfm.patch) adds fixed selection, Once, counters and proposal checks. The verified cache contained no compatible DFlash2 or EAGLE-3 weights for LFM. We also found none in our [public model search](https://huggingface.co/models?search=LFM2.5-2.6B) at study time. Qwen-specific weights are excluded.

The initial order is AR, n-gram (2, 4), stock DSpark K4, Full, FR32, Python 8K, Once and Round. Transfer n-gram with min-hits 1 from Qwen without assuming it is optimal for LFM. The five modes in the shared engine use K4/L4 and p_min 0. Vocabulary sizes are 128,000, 32,768 and three lists of 8,192. Rotate methods by `floor(b × 8 / 16)` in zero-based block b, reversing on the second pass. This yields 256 series and 2,624 measured responses.

## Decision criteria

The primary comparison is **Round vs. Full on 147 tasks**. Full won the [earlier LFM calibration](../../versions/v2.0/README.md). Confirm a gain when the lower paired 95% bound exceeds zero and Round matches AR on every output ID and stop reason in the primary subset. An interval containing zero leaves the direction uncertain. An upper bound below zero indicates a loss. Retain all differences. Comparisons with FR32, Python 8K and Once are descriptive.

Compute throughput, response latency and paired intervals as for Qwen. Resample 16 blocks with replacement 50,000 times using seed 20261228. Keep both passes and all methods of each block together. Do not execute functions or estimate pass@1.

## Task history

The [ID list and ORX sources](../humaneval/lfm-history.json) account for matches to the same underlying task, including JavaScript versions and variants with explanations. We found no explicit HumanEval IDs in the router’s training set. This check does not cover target or drafter pretraining.

| LFM subset | Tasks | Responses per method |
|---|---:|---:|
| Full HumanEval | 164 | 328 |
| Exclude six router calibration tasks and six v2.0 fixed-vocabulary selection tasks | 152 | 304 |
| **Exclude all documented calibration tasks**, including five additional verification-length tasks | **147** | **294** |
| Also exclude 12 archive test, 12 live test and nine reserved verification-length tasks | 114 | 228 |
| Shared subset outside training and calibration for both models | 122 | 244 |

Exclude all nine reserved IDs from the strict subset even if earlier verification-length work did not generate outputs for every ID. Length calibration leaves L4 unchanged here. The 152-task subset applies only v2.0 exclusions. For the shared subset take the union of both models’ exclusions. Qwen already excluded five of the LFM calibration IDs.
