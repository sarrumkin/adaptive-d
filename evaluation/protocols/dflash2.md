# Adaptive-DFlash2 on Qwen3-1.7B

[Protocol archive](README.md#provenance) · [Results](../../results/dflash2/README.md) · [Reproduction](../dflash2/README.md)

This protocol predates measurement. It builds on the [Adaptive-DSpark study](dspark.md) at [`16481f7a`](https://github.com/sarrumkin/adaptive-d/commit/16481f7a29737ff11d3fdd494e3b3a32dd3f3e0f). Train the router first on `research/dflash2-router`. Create a separate `orx/adaptive-dflash2` branch from the frozen policy commit for repeated measurements. Retain the original DSpark weights, results and modes.

**Primary hypothesis.** At K4/L4, choosing a DFlash2 vocabulary each round (Round) yields more tokens per second than the fastest constant vocabulary (Fixed) selected on calibration in the same engine. Require final token IDs and stop reasons to match greedy Qwen (AR). The practical target is a gain of at least 3%.

**Pilot.** Before training, run stock DFlash2, the new Full, FR32 and Python 8K on one calibration block. This checks all three projection widths on the same ten prompts. If projection and candidate selection get cheaper while overall round time stays flat, measure overhead from splitting the graph. Use the pilot only for diagnostics. A single block cannot determine the best vocabulary or establish a speed gain.

| Comparison | Effect under test |
|---|---|
| New Full vs. stock DFlash2 K4 | Cost of changing the computation graph |
| H1. Fixed vs. new Full, plus FR32 and each 8K vs. Full | Savings from one constant shortlist |
| **H2. Round vs. Fixed** | Net benefit of the router within one engine |
| H3. Round vs. Once | Benefit of revisiting the choice within a response |
| H4. Round vs. stock DFlash2 K4 | Effect of the complete change to the original drafter |
| H5. Round vs. Adaptive-DSpark Round | Relative speed of the two adaptive methods on one machine |

All five hypotheses predict a positive change for the first method. If Full wins on calibration, H1 separately compares the best of the four shortlists with Full. All five use 120 prompts. H3 also has a predefined Mixed comparison. Intervals for H1, H3, H4 and H5 are descriptive. Keep comparisons and test composition fixed regardless of calibration outcomes.

## 1. Check whether pruning can reduce round time

Use the [pinned Q8_0 models and llama.cpp](../../artifacts/assets.json) and [Qwen lists](../../artifacts/Qwen3-1.7B/vocabularies/manifest.json) without changing IDs, row order or lexical features. All 151,936 tokenizer entries in the local GGUFs agree. Full has 151,936 rows, FR32 has 32,768 and Russian, Python and Spanish have 8,192 each. Freeze Qwen, the drafter and selector.

The [DFlash2](https://inco.ai/blog/dflash2/) selector scores adjacent pairs. The pinned drafter has hidden size 2,048, selector rank 256 and top-k 16. For K4, put the anchor at position 0 and four masks at positions 1–4. Use L4, zero cutoff and fixed length.

1. Split hidden-state computation and output projection in the pinned llama.cpp `src/models/dflash2.cpp`. Retain greedy selection by pair scores in `common/speculative.cpp`. Keep the stock path accessible. Store source and patch under [src/Qwen3-1.7B/](../../src/Qwen3-1.7B/).
2. At load time, copy rows of Qwen’s shared output matrix in shortlist order without requantization. Compute only the selected projection and its top 16 per position. Read logits by local index and restore global IDs before accessing predecessor and successor tables. Both selector tables remain full. The anchor may be outside the shortlist. Qwen always verifies with its full vocabulary.
3. On five [development prompts](../design.py), compare proposals, positions, round boundaries and final responses across stock DFlash2, new Full and teacher Full. On 12 rounds independently check all four shortlists by restricting full logits **before** top-16 selection. Include pair scores and final IDs. Filtering the existing Full top 16 would discard possible replacements. Inspect the graph to verify that live inference runs one draft projection.
4. On 60 calibration prompts, measure AR, stock DFlash2 K4, new Full and four shortlists. Compute progress and milliseconds per round for each head. Separately profile projection, top-16 selection, pair selection, state reads and switching. If new Full slows down, first identify CPU and Metal synchronization costs. Report the difference from stock even if Round beats Fixed.

### Evidence from earlier calibration

In [the saved calibration responses](../../results/dspark/data/calibrate/responses.jsonl.gz), stock `dflash2-4` produced 4,767 counted tokens over 2,356 rounds in 57,073.723 ms. This gives 83.52 tokens/s and 24.22 ms per round. At this throughput a loss of 0.10 tokens of progress requires saving about 1.20 ms per round after routing overhead. Recompute the threshold for the new engine.

| ID filter, six AR responses per row | FR32 | Specialist 8K |
|---|---:|---:|
| `flores-en-ru/` | 410 / 477 | Russian 474 / 477 |
| `flores-ru-es/` | 399 / 449 | Spanish 437 / 449 |
| `humaneval-py/` | 521 / 564 | Python 522 / 564 |

Count occurrences of `tokens[1:]` in the corresponding `.i32` list, including repeats and subsequent EOS. This measures vocabulary coverage. Acceptance requires the actual selector path. On `mgsm-ja/131`, the previous AR and stock DFlash2 K4 runs first differed at output token 81 with the same EOS stop. Check the full sequences on calibration and examine the first difference. Keep the panels unchanged if any calibration response differs from AR.

## 2. Train and freeze the policy

1. **Labels.** Reuse the [split](../data/README.md) of 240 training and 60 calibration prompts. DFlash2 Full drives generation. From identical states at all four positions, construct five independent drafts with pair selection. Count each draft’s matching prefix against the verified Qwen continuation up to the first error, from zero to four. Store [interval labels](../../training/labels.py) for truncation, exclude uncertain Full lengths and mask unknown alternative outcomes.
2. **Potential gain.** On Full calibration prefixes, estimate what a selector that knows all five accepted lengths in advance could achieve. Maximize total progress divided by total cost. Compare with the best constant choice on the same prefixes. Show sensitivity to both bounds of ambiguous outcomes. This estimate follows the Full trajectory. Other actions change later prefixes, so measure live throughput separately.
3. **Network input.** Use 123 observable prefix features, the Qwen state before the anchor and DFlash2 mask states at positions 1–3. The fourth mask serves projection checks. Exclude rejected suffixes, future tokens, answers, reference features and task labels. Estimate normalization on training data alone.
4. **New weights.** Train the [same architecture and objective](../../docs/training.md) from scratch with 8,315 inputs, 64 ReLU units and 36 outputs for stock, miss and rescue events at four lengths. Keep [hyperparameters](../../training/hyperparameters.json) fixed. On calibration only, compare against the old DSpark network on the same DFlash2 inputs. Retain the old network’s normalization but recompute costs and λ to isolate retraining.
5. **Cost.** Choose Fixed by maximum pooled calibration throughput among all five heads. Also choose the fastest 8K head. Resolve ties by the order Full, FR32, Russian, Python, Spanish. Cost C is total `predicted_ms` divided by rounds, pooling the three 8K lists. For epochs 2, 4, 8, 12 and 16, recompute λ using [Dinkelbach’s method](../../training/qwen.py) and maximize `1 + E[accepted prefix] − λC`. Select the epoch maximizing summed observed lower bounds on progress divided by summed selected costs, preferring the earlier epoch on ties.
6. **Validation.** Compare Python and C++ predictions and decisions on development inputs. Interleave stock DFlash2, Fixed, Once, Round, Full + FR32 only and 8K only on calibration prompts. Once keeps the first choice throughout a response. Check that the first decisions of Once and Round match. Separately compare Fixed with the same fixed head while computing and ignoring the router decision. This estimates feature extraction and inference overhead.
7. **Lock.** Before testing, save code, environment, hashes of models, inputs, lists and weights, epoch, costs, λ, method set and order. Give DFlash2 weights a distinct identifier to prevent loading a DSpark router with matching dimensions. Freeze the configuration before seeing test results.

## 3. Repeat the experiment on a separate branch

| Panel | Size and purpose | Modes |
|---|---|---|
| Main | 120 prompts, 12 blocks, two passes, cap 128. Retain all es→de translations and report the 108-prompt subset separately. | AR, n-gram (2, 4), DSpark K3, DFlash2 K4, EAGLE-3 K1, previous Adaptive-DSpark Round, five constant DFlash2 heads, Once, Round, Full + FR32 only and 8K only |
| Mixed | 12 prompts, 12 blocks, two passes, cap 512. Test Round against Once across explanation, Python and walkthrough. | AR, stock DFlash2 K4, Fixed, best fixed 8K, Once, Round, Full + FR32 only and 8K only. Remove duplicates. |
| HumanEval Python | 164 tasks, 16 blocks, two passes, cap 128. Primary Python subset of 134 IDs outside training and calibration. Also show all 164 and the historical subset of 68. | Repeat the nine modes of `orx/humaneval` at [`9e9e8ee7`](https://github.com/sarrumkin/adaptive-d/commit/9e9e8ee7111c9edacc7d7b73754310f45dd16ec5) with DFlash2 variants of FR32, Python, Once and Round. Add Adaptive-DSpark Round and Fixed for DFlash2 if absent. |

Use the same [HumanEval index](../humaneval/panel.tsv) as revision [`9e9e8ee7`](https://github.com/sarrumkin/adaptive-d/commit/9e9e8ee7111c9edacc7d7b73754310f45dd16ec5). Python and JavaScript variants share an ID. The 120 prompts were used in previous drafter comparisons, and 12 Python tasks recur in HumanEval. These are replications on known panels. Keep them separate and exclude them from tuning. Measure controls again alongside the new model on every panel.

**Platform.** Use local ORX with one active measurement on an Apple M1 Pro with 16 GiB, Metal, AC power and llama.cpp `7b923e60af99239b876f33c192b736623ab573cf` with a fixed patch. Use one slot, one request, a 2,048-token context, no context shifting or prompt caching, flash attention, one thread per CPU option, the Qwen template with thinking disabled, greedy generation and seed 42. Start a fresh server for each block and method with up to 24 warm-up tokens. Rotate method order by block and reverse on pass two as in the [original protocol](dspark.md). Retry a full incomplete series after failure, retain attempts and require a complete matrix.

**Measurement.** Divide summed `max(0, len(tokens) − 1)` by summed `predicted_ms / 1000`. Include routing, switching, pair selection and verification. Exclude loading, warm-up, prompt processing and the first token. Report response time, milliseconds and accepted tokens per round, switching frequency, head distribution, top-16 coverage of the target ID and path selection losses. The last two metrics use only positions with an accepted preceding prefix and known next ID. Keep detailed tracing outside timed runs.

**Decision.** For the sole primary comparison on 120 prompts, compute `100 × (TPS_Round / TPS_Fixed − 1)`. Draw 50,000 paired block bootstrap samples with replacement and seed 20261228. Keep both passes and all methods of each block together. Recompute pooled throughputs in each sample. Other intervals are descriptive.

- Confirm a panel gain if the lower 95% bound exceeds zero and both modes match AR on IDs and stop reasons for all 240 responses each. Report separately whether the point estimate reaches +3%.
- An interval containing zero leaves the direction uncertain. An upper bound below zero indicates a loss. Beating only stock DFlash2 is consistent with the benefit of one shortlist. Use Round vs. Once to assess repeated selection.
- Keep any divergent responses in throughput. Report task ID, pass, first differing token and stop reason. Check [quality and format](../quality.py) separately. AR agreement cannot establish HumanEval test success.
