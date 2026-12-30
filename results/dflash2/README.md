# Joint Qwen comparison and Adaptive-DFlash2 controls

[108-prompt paper results](measurements.md#paper-subset) · [Full HumanEval](measurements.md#full-humaneval) · [Protocol](../../evaluation/protocols/dflash2.md) · [Reproduction](../../evaluation/dflash2/README.md)

**Adaptive-DSpark and Adaptive-DFlash2 reached 99.12 and 94.64 tokens/s on the paper’s 108 prompts.** On all 164 HumanEval tasks they reached 171.74 and 169.79 tokens/s. These runs measured both adaptive drafters alongside their stock baselines on the same Apple M1 Pro.

Here **Round** means Adaptive-DFlash2. **Once** keeps the DFlash2 router’s first decision for the entire answer. **Full** uses every vocabulary row in the modified DFlash2 engine. **FR32** was its fastest fixed vocabulary on calibration. The raw files call Adaptive-DSpark `dspark_round`.

[Weights](../../artifacts/Qwen3-1.7B/dflash2/router.bin) · [Pre-test settings](../../artifacts/Qwen3-1.7B/dflash2/locked.json) · [Records](data/) · [Summary](summary.json) · [Runs and SHA-256 digests](runs.json)

## Five hypotheses on 120 prompts

The registered comparison retained all 120 prompts. **Adaptive-DFlash2 gained 2.64% over FR32**, with a paired 95% interval from +1.68% to +3.59%. The point estimate fell below the 3% practical target. All 3,600 responses matched AR on token IDs and stop reasons.

| Comparison A / B | A, tokens/s | B, tokens/s | TPS change | 95% CI | Blocks won by A |
|---|---:|---:|---:|---:|---:|
| H1 · FR32 / Full | 84.84 | 81.58 | +3.99% | [+3.07%, +4.81%] | 12/12 |
| **H2 · Round / FR32** | **87.08** | **84.84** | **+2.64%** | **[+1.68%, +3.59%]** | **11/12** |
| H3 · Round / Once | 87.08 | 81.51 | +6.82% | [+4.94%, +8.56%] | 11/12 |
| H4 · Round / stock DFlash2 K4 | 87.08 | 82.09 | +6.07% | [+5.52%, +6.67%] | 12/12 |
| H5 · Round / Adaptive-DSpark | 87.08 | 91.21 | −4.53% | [−5.38%, −3.71%] | 0/12 |

H2 was the sole primary comparison. The gains were +2.58% and +2.70% on the two passes. H1, H3 and H4 exceeded 3%. H5 favored Adaptive-DSpark in every block. Intervals for secondary hypotheses and additional subsets are descriptive.

Round was the fastest DFlash2 variant on this workload. Across all methods, n-gram (2, 4) led on the original 120 prompts at 95.34 tokens/s. On code, Adaptive-DSpark reached 174.33, Adaptive-DFlash2 167.58 and n-gram 114.19 tokens/s. The ranking depends on the workload.

## Why faster rounds matter

| Method | Rounds | Accepted proposals per round | Output tokens per round | ms per round | Mean response, s |
|---|---:|---:|---:|---:|---:|
| Stock DFlash2 K4 | 10,188 | 0.891 | 1.891 | 23.036 | 1.115 |
| Full | 10,188 | 0.891 | 1.891 | 23.181 | 1.121 |
| FR32 | 10,628 | 0.812 | 1.813 | 21.368 | 1.083 |
| Once | 11,152 | 0.727 | 1.728 | 21.194 | 1.122 |
| **Round** | **10,300** | **0.870** | **1.870** | **21.481** | **1.059** |
| Adaptive-DSpark | 10,372 | 0.856 | 1.858 | 20.365 | 1.017 |

Output tokens per round include the target step. End-of-sequence and length limits can make this value differ slightly from one plus the mean accepted proposals per round.

- **Static pruning.** Splitting the graph while retaining Full cost 0.62% relative to stock DFlash2. FR32 saved 1.81 ms per round against Full, enough to offset the shorter accepted prefixes. Fixing an 8K list reduced throughput relative to Full by 16.22% for Russian, 9.11% for Python and 16.01% for Spanish.
- **Repeated selection.** Relative to FR32, Round advanced 3.18% further each round for 0.53% more time per round. It needed 328 fewer rounds for the same 19,266 counted tokens. Total decode time fell from 227.10 to 221.26 seconds. Feature extraction and selection averaged 103 µs per round.
- **Comparison with DSpark.** Adaptive-DFlash2 advanced slightly further per round than Adaptive-DSpark but took 1.12 ms longer. At that progress rate, matching Adaptive-DSpark would require about 20.51 ms per round, a saving of roughly 0.97 ms. Eliminating the router computation alone would be insufficient.
- **Specialist lists.** Choosing among five vocabularies beat a choice between Full and FR32 by 1.71% [1.18%, 2.20%]. Restricting the choice to the three 8K lists reduced throughput to 81.99 tokens/s. Of 10,300 Round decisions, 11.1% used Full, 20.8% FR32, 29.1% Russian, 8.4% Python and 30.5% Spanish. The vocabulary changed in 236 of 240 responses.

## Additional workloads

**Paper subset of 108 prompts.** Round reached 94.64 tokens/s vs. 91.55 for FR32, a gain of +3.37% [2.20%, 4.50%]. Across two passes on the 12 Spanish-to-German translations excluded from this subset, Round took 40.71 seconds and FR32 40.47 seconds. The registered comparison above retains all 12.

**Mixed.** Round switched vocabularies 1,802 times in 24 responses to 12 long prompts. It reached 109.73 tokens/s vs. 106.94 for Once, a gain of +2.61% [1.57%, 3.84%]. Its rounds were 0.68 ms shorter on average despite slightly less progress. The gain over FR32 was +6.00% [3.17%, 9.79%]. All 192 responses matched AR on IDs and stop reasons. On the first pass, 11 of 12 answers per method passed the format check.

Russian and Spanish together accounted for 67.8% of Round decisions in first-pass explanations. Within code blocks this fell to 5.1%, while the share of Python rose from 2.8% to 24.9%. Full and FR32 together accounted for 70.1% of code rounds. Markdown fences determined section boundaries.

### HumanEval Python

All 3,280 responses across 164 tasks, ten methods and two passes matched AR. The primary Python subset excludes 24 training and six calibration tasks, including source IDs seen as JavaScript variants.

| Subset | Round, tokens/s | FR32 | Stock DFlash2 | Adaptive-DSpark | Round vs. FR32 | 95% CI |
|---|---:|---:|---:|---:|---:|---:|
| **134 held out** | **167.19** | **159.49** | **162.38** | **168.98** | **+4.83%** | **[+3.39%, +6.24%]** |
| All 164 | 169.79 | 160.74 | 164.44 | 171.74 | +5.63% | [+4.26%, +6.91%] |
| 68 outside previous panels | 168.41 | 158.58 | 163.46 | 169.82 | +6.20% | [+3.88%, +8.49%] |

On 134 tasks, Round beat FR32 in 15 of 16 blocks. It beat fixed Python 8K by 6.70%, Once by 4.85% and stock DFlash2 by 2.96%. The difference from Adaptive-DSpark was −1.06% [−2.44%, +0.20%], leaving the direction uncertain. Round switched vocabularies in all 268 responses. Python 8K accounted for 42.1% of rounds, FR32 for 39.7% and Full for 17.8%.

On pass one, 53 of the 134 responses hit the 128-token cap. Eighty parsed with the requested function name. We did not run generated solutions or estimate pass@1.

## Implementation and training checks

We kept the original Qwen IDs, order, features and SHA-256 digests. Full has 151,936 rows, FR32 has 32,768 and Russian, Python and Spanish have 8,192 each. Each shortlist gathers Q8_0 rows from the frozen Qwen matrix. The drafter selects the top 16 within that list and restores global IDs before scoring pairs. The verifier retains the entire vocabulary. Live inference runs only the selected projection.

### Pair selector

On [five development prompts](data/verify/verification.json), Full and the teacher reproduced stock DFlash2 positions, anchors and proposals for 142 rounds after warm-up. Host and device Qwen states and all prefix features matched. An independent check of 12 rounds and five heads found agreement on the logits of all 240 top-16 sets and all 240 chosen tokens. Across 61,440 pair scores, the largest CPU vs. Metal absolute difference was 0.0000153. The anchor ID was outside the shortlist in 35 of 60 checks.

Synchronous diagnostics on 142 rounds gave median times through selector output of 2.717 ms for Full, 0.815 ms for FR32 and 0.420–0.426 ms for 8K. Reading the Qwen state took a median 1 µs. With the destination 8K head fixed, changing the preceding head gave a median paired difference of +9.5 µs. These diagnostic times come from separate runs and cannot be added to the measured live round latency.

### Calibration and policy

On [60 calibration prompts](data/calibrate/selection.json), FR32 won at 84.60 tokens/s and Python led the specialists at 73.19. Round costs were 24.705 ms for Full, 22.666 ms for FR32 and 22.293 ms for all three 8K lists. Calibration and validation used separate server runs. Compare variants within each run.

Training used 9,765 of 9,923 rounds on 240 prompts and calibration used 2,316 of 2,356. We excluded ambiguous Full lengths and masked unknown outcomes on the other heads. We trained the 8,315-input, 64-hidden-unit, 36-output network from scratch for 16 epochs. Progress per unit cost selected [epoch 4](data/train/model.json), with λ = 0.0903899184 tokens/ms. On fixed Full prefixes, [selection with known acceptance lengths](data/train/oracle.json) suggested potential gains of 12.44% to 12.49% over the best fixed choice. Other decisions would change the future prefixes.

| Validation on the same 60 prompts after training | Tokens/s |
|---|---:|
| Stock DFlash2 | 84.77 |
| Fixed FR32 | 85.85 |
| FR32 with router output computed and ignored | 85.61 |
| DSpark weights on DFlash2 states with new costs and λ | 88.28 |
| Once | 83.78 |
| **Round with new weights** | **89.81** |
| Full and FR32 only | 88.33 |
| 8K only | 83.54 |

In [this validation run](data/train/summary.json), new weights gained 1.74% over transferred weights and 4.62% over FR32. Computing the router while forcing FR32 increased mean round time by 0.061 ms. This difference between full runs is subject to noise. [Python and C++ agreed on all 155 decisions](data/train/validation.json). Once and Round agreed on the first choice for all 60 prompts. Commit [`e44562e5`](https://github.com/sarrumkin/adaptive-d/commit/e44562e5438e78a5b65c137b0b4f3d2056260cd5) locked the policy and comparisons before testing.

On calibration task `mgsm-ja/131`, stock DFlash2, all five constant heads and Round differed from greedy AR. At token 81, AR returned ID 16 (digit one) and DFlash2 ID 5373 (ideographic comma). The outputs were 117 and 123 tokens long. Both stopped at EOS and gave the correct answer, 30. The summary retains the discrepancy. These records do not establish its cause.

### Where a continuation is lost

The [position analysis on Full prefixes](data/teacher/selector.json) counts only known next tokens following a prefix matched by that head. After a head misses, its remaining positions in the round are excluded. This explains the different denominators. A selector miss means the target ID appeared in the top 16 but the greedy path chose another token.

| Head | Eligible positions | In top 16 | Correct choice | Outside top 16 | Selector miss |
|---|---:|---:|---:|---:|---:|
| Full | 4,425 | 3,454 | 2,450 | 971 | 1,004 |
| FR32 | 4,168 | 2,956 | 2,114 | 1,212 | 842 |
| Russian | 3,492 | 1,768 | 1,289 | 1,724 | 479 |
| Python | 3,657 | 1,835 | 1,519 | 1,822 | 316 |
| Spanish | 3,508 | 1,721 | 1,313 | 1,787 | 408 |

## Scope

- One Apple M1 Pro with 16 GiB, Metal, one slot, Qwen3-1.7B Q8_0, greedy decoding with thinking disabled and a 2,048-token context. DFlash2 used four masks and verified up to four proposals. Methods rotated by block and ran in reverse order on pass two. We checked source and binary digests across runs, including ten binaries.
- Throughput divides total output IDs after the first token of each response, including subsequent EOS, by total decode time. Response time includes prompt processing. Loading and warm-up are excluded. Each of 50,000 paired resamples kept both passes of each block together, with seed 20261228. Intervals use the 2.5th and 97.5th percentiles.
- The main panel was used in earlier studies. Twelve Python tasks also occur in HumanEval. We analyze the panels separately. The findings apply to these prompts and this setup. This study did not vary the target, hardware, batch size or sampling strategy.
- Matching AR checks output reproducibility on these inputs. On the main panel’s first pass all methods achieved translation chrF2 of 46.26, 4/24 exact passage answers, 12/36 correct completed numeric answers and 17/24 functions with the requested name and valid syntax. Mixed format and HumanEval syntax checks cannot establish functional correctness.
