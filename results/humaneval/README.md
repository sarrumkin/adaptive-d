# Adaptive-DSpark on HumanEval Python

[Qwen tables](qwen/README.md) · [LFM tables](lfm/README.md) · [Reproduction](../../evaluation/humaneval/README.md) · [Joint Qwen run with Adaptive-DFlash2](../dflash2/README.md#humaneval-python)

**Adaptive-DSpark improved throughput over FR32 on Qwen and matched every greedy AR response.** On LFM both Adaptive-DSpark and FR32 were faster than Full, the earlier calibration winner. All accelerated methods differed from AR on one LFM task. The [paper](../../paper/main.pdf) uses this study for Table 6 and the later [joint Qwen measurement](../dflash2/measurements.md#full-humaneval) for Table 5.

We ran two local ORX experiments on one Apple M1 Pro with Metal. Each covered 164 tasks, two passes in different method orders and one request at a time, for 5,576 timed responses. The primary subsets exclude each router’s training and calibration tasks. Decode throughput divides total output tokens after the first token of each response by total decode seconds. Paired 95% intervals use 50,000 resamples of 16 blocks with replacement, keeping both passes together.

| Method | Qwen3-1.7B Q8_0, 134 tasks, tokens/s | LFM2.5-2.6B Q8_0, 147 tasks, tokens/s |
|---|---:|---:|
| AR | 72.74 | 54.51 |
| n-gram (2, 4) | 116.70 | 58.38 |
| Stock DSpark | 125.02 (K3) | 86.68 (K4) |
| DFlash2 K4 | 154.12 | — |
| EAGLE-3 K1 | 88.76 | — |
| Full | — | 89.91 |
| FR32 | 150.17 | 96.19 |
| Python 8K | 152.73 | 94.10 |
| Route once | 151.64 | 94.59 |
| **Adaptive-DSpark** | **156.62** | **96.27** |

Compare speeds within columns. The models have different tokenizers, drafters and llama.cpp builds. We found no compatible public DFlash2 or EAGLE-3 weights for LFM at study time. Full was the preselected LFM control. All vocabulary variants for a given target used the same K4/L4 engine. In the run files, `round` means Adaptive-DSpark and `once` keeps the first router decision.

## The same 122 tasks on both models

Excluding the union of both models’ training and calibration tasks leaves 122 tasks. The relative throughput changes below use paired 95% intervals and are descriptive.

| Adaptive-DSpark vs. | Qwen | LFM |
|---|---:|---:|
| FR32 | +4.22% [+1.67%, +6.61%] | −0.14% [−0.62%, +0.35%] |
| Python 8K | +2.19% [−0.53%, +4.79%] | +2.29% [+0.76%, +3.88%] |
| Route once | +3.01% [+0.20%, +5.60%] | +1.93% [+0.78%, +2.99%] |

Both targets gained from repeated choices over Route once. The comparison with FR32 on LFM remains uncertain even with identical task composition. [Qwen data](qwen/additional.json) · [LFM data](lfm/additional.json)

## Qwen3-1.7B Q8_0

**On 134 tasks outside router training and calibration, Adaptive-DSpark improved throughput by 4.29% over FR32** (95% CI +1.67% to +6.79%). FR32 led the earlier general calibration. Adaptive-DSpark won 12 of 16 blocks, with gains of 4.67% on the first pass and 3.91% in reverse method order.

Adaptive-DSpark had the highest measured throughput among nine methods. The difference from DFlash2 was +1.62% [−0.74%, +3.83%]. Mean response times were 0.758 s for Adaptive-DSpark, 0.767 s for DFlash2, 0.785 s for FR32 and 1.466 s for AR. Adaptive-DSpark saved about 27 ms per response over FR32.

### How switching affected Qwen

Every variant below generated the same 25,776 counted tokens in 268 responses. Adaptive-DSpark took slightly longer per round than Route once and Python 8K, but needed fewer rounds. Mean round time divides total decode time by round count.

| Vocabulary policy | Proposals accepted | Rounds | Output tokens per round | ms per round | Decode seconds |
|---|---:|---:|---:|---:|---:|
| FR32 | 60.62% | 7,554 | 3.412 | 22.72 | 171.65 |
| Python 8K | 58.10% | 7,782 | 3.312 | 21.69 | 168.77 |
| Route once | 59.20% | 7,682 | 3.355 | 22.13 | 169.98 |
| Adaptive-DSpark | 63.39% | 7,318 | 3.522 | 22.49 | 164.58 |

Adaptive-DSpark switched lists in 266 of 268 responses, choosing Python 8K in 63.4% of rounds and FR32 in 25.0%. The gain over Route once was +3.28% [+0.69%, +5.66%] and over fixed Python 8K +2.55% [+0.09%, +4.87%]. Both comparisons are descriptive.

### Qwen sensitivity checks

[Pass one in isolation](qwen-pass1/pass-1.md) is a diagnostic extract of this same run. All primary estimates below pool both passes.

| Qwen subset | Tasks | Adaptive-DSpark, tokens/s | FR32, tokens/s | Gain and paired 95% CI |
|---|---:|---:|---:|---:|
| Full benchmark | 164 | 159.05 | 151.23 | +5.17% [+2.75%, +7.39%] |
| Primary | 134 | 156.62 | 150.17 | +4.29% [+1.67%, +6.79%] |
| No overlap with documented prior panels | 68 | 157.50 | 149.62 | +5.27% [+2.90%, +7.78%] |

The primary subset includes 12 tasks from the last test and 54 more from the archive. The [index](../../evaluation/humaneval/panel.tsv) lists all overlaps. On 68 tasks, the interval against Python 8K spans −0.14% to +6.05%.

We repeated two series after a loss of AC power. Only completed attempts meeting the protocol conditions count. An [additional check](qwen-audit.json) removes both affected blocks from both passes, leaving 118 tasks in 14 blocks. The gain over FR32 was +3.82% [+1.03%, +6.40%] and over Python 8K +2.50% [−0.23%, +5.09%]. The Python 8K comparison is sensitive to task composition.

### Output checks

The full set contains 2,952 responses. All 2,624 comparisons with AR matched on output IDs and stop reasons. On the primary subset each method reached the 128-token cap on 53 of 134 tasks in each pass. AR agreement does not measure task correctness.

[Qwen protocol](../../evaluation/protocols/humaneval-qwen.md) · [Methods and intervals](qwen/README.md) · [Summary](qwen/summary.json) · [Raw responses](qwen/responses.jsonl.gz)

## LFM2.5-2.6B Q8_0

**Adaptive-DSpark beat Full on speed by 7.08% [+6.24%, +7.96%] on 147 tasks. The registered criterion also required exact AR agreement, which failed on task 44.** Adaptive-DSpark and Full matched each other on all 328 responses. Adaptive-DSpark beat Full in all 16 blocks, gaining 7.17% on the first pass and 6.99% on the second.

The difference from FR32 was +0.09% [−0.35%, +0.55%], with +0.20% on pass one and −0.03% on pass two. Mean response times were 1.127 s for Adaptive-DSpark, 1.128 s for FR32, 1.187 s for Full and 1.759 s for AR. Adaptive-DSpark gained 1.78% [+0.58%, +3.08%] over Route once and 2.31% [+0.82%, +3.88%] over Python 8K.

### How switching affected LFM

For the same 23,930 counted tokens, Adaptive-DSpark required 300 more rounds than Full. The reduction from 43.66 to 38.86 ms per round offset the extra rounds. FR32 was close on both measures. The router switched lists in all 294 responses. It chose FR32 in 59.0% of rounds and Python 8K in 37.1%.

| Vocabulary policy | Proposals accepted | Rounds | Output tokens per round | ms per round | Decode seconds |
|---|---:|---:|---:|---:|---:|
| Full | 74.11% | 6,096 | 3.926 | 43.66 | 266.16 |
| FR32 | 69.05% | 6,376 | 3.753 | 39.02 | 248.78 |
| Python 8K | 64.65% | 6,740 | 3.550 | 37.73 | 254.31 |
| Route once | 66.34% | 6,598 | 3.627 | 38.34 | 252.99 |
| Adaptive-DSpark | 68.79% | 6,396 | 3.741 | 38.86 | 248.57 |

### Agreement with AR

Across the full set, 2,282 of 2,296 pairs matched AR in both IDs and stop reason. All 14 differences came from one task in both passes for seven methods. On task 44, the first 47 tokens matched. AR then used `divmod`, while every accelerated method used separate `%` and `//` operations. AR produced 78 tokens and each accelerated method produced 81. All stopped at EOS. This experiment cannot identify the cause.

On the primary subset, Adaptive-DSpark matched AR in 292 of 294 responses. Each method used the full 128 tokens on 25 of 147 tasks per pass. The primary calculation retains every response, including task 44. An [additional check](lfm-audit.json) on the 146 tasks where every method agreed with AR gives +7.11% [+6.27%, +8.00%] over Full. We defined this subset after observing the difference.

### LFM overlap and sensitivity checks

In the [archive of 528 training records](lfm-overlap.json) we found no HumanEval matches by the IDs and prompt texts checked. The primary subset excludes six router calibration tasks, six fixed-vocabulary selection tasks and five further verification-length calibration tasks. Of the 147 remaining tasks, 12 appeared in the archive test, 12 in the live test and nine were reserved for verification length. The [ID list](../../evaluation/humaneval/lfm-history.json) accounts for alternate programming languages. We did not audit language model or drafter pretraining.

| LFM subset | Tasks | Adaptive-DSpark, tokens/s | Full, tokens/s | Gain and paired 95% CI |
|---|---:|---:|---:|---:|
| Full benchmark | 164 | 96.42 | 89.94 | +7.21% [+6.48%, +8.00%] |
| Only v2.0 calibration tasks excluded | 152 | 96.31 | 89.87 | +7.17% [+6.39%, +7.99%] |
| Primary | 147 | 96.27 | 89.91 | +7.08% [+6.24%, +7.96%] |
| No overlap with documented prior panels | 114 | 96.36 | 89.55 | +7.61% [+6.60%, +8.59%] |

[LFM protocol](../../evaluation/protocols/humaneval-lfm.md) · [Methods and intervals](lfm/README.md) · [Summary](lfm/summary.json) · [Raw responses](lfm/responses.jsonl.gz)

## Scope and provenance

These measurements cover greedy generation of one function with a 128-token cap on this Mac. Speedup over AR measures the whole method. The comparison with Route once isolates the contribution of repeated selection. Outside the one primary comparison per model, intervals are descriptive without multiple-comparison correction. We verified output IDs and stop reasons. We did not run functions or estimate pass@1.

| Model | ORX run | Source | Environment and checksums |
|---|---|---|---|
| Qwen | `d45a82e3-f447-401e-9a0c-5b549046745f` | [`9e9e8ee7`](https://github.com/sarrumkin/adaptive-d/commit/9e9e8ee7111c9edacc7d7b73754310f45dd16ec5) | [Build](qwen/provenance.json) · [Export](qwen/sha256.json) |
| LFM | `f50f8343-e904-4c8b-a421-312aca2b138b` | [`7481506e`](https://github.com/sarrumkin/adaptive-d/commit/7481506e6889cd2a7501b1a3fae9dfb0426b5ddc) | [Build](lfm/provenance.json) · [Export](lfm/sha256.json) |
