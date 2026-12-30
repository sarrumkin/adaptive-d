# Adaptive-DSpark on Qwen3-1.7B

[All 14 modes on 108 prompts](subset.md) · [Original 120 prompts](measurements.md) · [Protocol](../../evaluation/protocols/dspark.md) · [ORX runs](runs.json) · [Prompt index](data/panel.tsv) · [Recompute](../../evaluation/README.md)

This study isolates vocabulary choices in the same DSpark K4 engine. **Round** means Adaptive-DSpark. **Once** uses the first vocabulary for the whole answer. The [joint Qwen comparison](../dflash2/README.md) measured Adaptive-DSpark again alongside Adaptive-DFlash2.

**On 108 prompts, Adaptive-DSpark reached 98.37 tokens/s, n-gram 96.65 and FR32 93.12.** FR32 was the fastest fixed choice on calibration. Adaptive-DSpark beat it in all 12 blocks by **5.64%** overall (95% CI +4.29% to +6.94%). The difference from n-gram was +1.78% (−1.90% to +5.82%).

## Why 108 prompts?

After inspecting the original results, we set aside 12 Spanish-to-German translations because the router lacked a German vocabulary. We removed the same prompt from each block for all 14 modes in both passes. This left nine prompts per block and 216 responses per mode. All 24 XQuAD questions remain, including the German ones. Training and calibration were unchanged.

Round took 3.10 fewer decode seconds than n-gram on the 108 prompts and 11.33 more seconds on the other 12. This [changes the ordering](subset.md#where-the-difference-comes-from) on the full sample. Measuring the effect of a German vocabulary would require testing both router versions on identical prompts.

Round led the 14 modes on code and math at 172.81 and 113.49 tokens/s. **Passage QA favored n-gram**, 121.40 against 90.91 tokens/s for Round. The advantage held [in both XQuAD languages](subset.md#questions-about-a-passage). On Russian questions, for example, n-gram reached 115.63 and Round 88.97. A repeated passage lets n-gram propose tokens without running a neural drafter.

## What each change contributes

| Change on 108 prompts | Comparison within one engine | TPS gain |
|---|---|---:|
| Prune both draft projections | FR32 vs. Full | +16.05% |
| Let the router choose before each block | Round vs. FR32 | +5.64% |
| Revisit the choice within a response | Round vs. Once with the same weights | +8.79% |
| Add three specialist lists | Round vs. choosing between Full and FR32 | +4.95% |
| Vary the contents at a fixed width | Choose among the three 8K lists vs. fixed Python | +11.63% |

Each row uses a different reference, so the gains cannot be added. Round beat FR32 by 5.58% on pass one and 5.69% on pass two. We used 50,000 bootstrap resamples of whole blocks with all methods and both passes together. Intervals describe the chosen subset and do not account for its selection.

Once and Round made identical first choices in all 216 responses. Later, Round switched vocabularies 2,438 times across 186 responses. It chose Python in 440 of 638 rounds on Python functions. The router saw the prefix and hidden states. We assigned task labels to the decisions after generation.

DFlash2 K4 led the three stock neural drafters in this run at 88.53 tokens/s. Round beat it by 11.12%. Stock DSpark K3 reached 78.13 tokens/s and EAGLE-3 K1 reached 71.72. These comparisons include implementation differences. The controls above isolate vocabulary choice within DSpark K4.

## How we measured speed

We ran llama.cpp with Metal on an Apple M1 Pro with 16 GiB of memory, Q8_0 quantization, one active request and greedy decoding. We counted output tokens after the first token of each response, including subsequent EOS, and divided their total by total decode time. This includes routing, switching and verification. Across both passes, Round generated 17,086 counted tokens in 173.689 seconds. FR32 took 183.479 seconds.

Mean time from sending the request to parsing the final response was 0.945 s for Round, 0.959 s for n-gram, 0.991 s for FR32 and 1.157 s for AR. The 95th percentile was higher for Round than for AR (1.976 s vs. 1.777 s). Loading and warm-up were timed separately. The drafter’s vocabularies were already resident.

## Switching vocabularies within a response

On [12 separate Mixed prompts](../../evaluation/data/mixed.json), Round reached **111.86 tokens/s vs. 94.98 for Once (+17.77%, 95% CI +13.14% to +23.61%)**. It won all 12 blocks against Once and 11 against FR32 (107.50 tokens/s, +4.05% for Round). Mean response times were 3.293 s for Round, 3.848 s for Once and 3.420 s for FR32. Mixed used the same settings as the main test. We tested seven modes here, excluding n-gram and other drafters.

The first prompt, `mixed-ru/count_restarts`, asks how to detect counter restarts from decreasing readings. For `[4, 8, 2, 2, 5, 1]` the model identified both drops, 8 → 2 and 5 → 1. On pass one the 196 rounds covered an explanation (Russian in 52 of 58 rounds), code (Python in 15 of 30) and a walkthrough (Russian in 57 of 108). The router switched 82 times, including within a section.

| Round | Anchor index | Prefix ending, translated for prose | Vocabulary | Predicted accepted length | Accepted out of 4 |
|---:|---:|---|---|---:|---:|
| 35 | 46 | value. If | Russian | 0.17 | 0 |
| 65 | 101 | `if not readings` | Python | 3.52 | 4 |
| 68 | 110 | `restarts` | Python | 3.99 | 4 |
| 86 | 165 | `return` | Python | 1.88 | 0 |
| 127 | 251 | The second value is `8` | Russian | 1.15 | 1 |

Round and anchor indices start at zero. Markdown fences in the original output IDs define section boundaries. We assign a round to the first position after the anchor. Across both passes of this example, Round reached 98.31 tokens/s, Once 81.73 and FR32 100.30. Here Round trailed FR32 by 1.98%.

The [events archive](data/mixed/rounds.zip) contains `mixed-p0-b00-round-a0.events`. Request 1 follows warm-up. After [full analysis](../../evaluation/README.md#rescore-outputs), look up `mixed-ru/count_restarts` in `build/analysis/mixed/rounds.json` for every decision. The [example test](../../tests/test_results.py) checks switches, section counts, predictions and accepted tokens without model downloads.

```sh
python3 -m unittest discover -s tests -p test_results.py -k example -v
```

All 144 paired comparisons matched AR on token IDs and stop reasons. On pass one, 11 of 12 responses passed the structural check. For `clamp_readings`, the model added a second Python block calling the function. Two responses reached the length limit. Region labels describe vocabulary use and do not grade the explanation.

## Registered test on 120 prompts

We [fixed the comparison with FR32](locked.json) before testing. Round reached **90.53 tokens/s vs. 86.33 for FR32** (+4.86%, 95% CI +3.80% to +5.83%), winning all 12 blocks. The full sample includes all three translation directions.

[Tables](measurements.md) · [Throughput by task](task-speed.svg) · [Summary](summary.json) · [Response records](data/test/responses.jsonl.gz)

### Output agreement and quality

All 13 draft modes matched greedy AR on IDs and stop reasons in 3,120 pairs, including all 240 for Round. We observed differences on calibration, so exact agreement outside this test is an open question.

On pass one, mean translation chrF2 was 46.26. Four of 24 normalized XQuAD answers matched their references. On MGSM, 12 of 36 answers ended with the correct number and EOS, and another 17 reached the 128-token cap. Of 24 functions, 17 parsed with the requested name. The [checks](../../evaluation/quality.py) cover format and selected answer properties. We did not execute generated programs.

### Checks before training

- On five development prompts, Full and the teacher reproduced stock DSpark K4 proposals in all 145 measured and eight warm-up rounds. Pruned heads matched all 192 independently computed CPU IDs. The 123 lexical features and independently read target states matched. [Verification](data/verify/verification.json)
- Of 10,015 rounds on 240 training prompts, 9,839 had an exact accepted prefix length for Full. Of 2,345 rounds on 60 calibration prompts, 2,303 were usable. For each alternative we stored bounds and masked ambiguous events in the loss. [Training labels](data/teacher/train-labels.json) · [Calibration labels](data/teacher/cal-labels.json)
- Qwen evaluated all five proposals directly from shared states. LFM used top-16 reconstruction. The tokenizers, training sizes and [vocabulary recipes](../../evaluation/data/README.md) also differ. Both use the same network design, objective and decision rule. [Training](../../docs/training.md)

### Calibration and transfer

We tested [31 configurations](data/calibrate/selection.json) on 60 prompts. FR32 won among fixed vocabularies, Python among 8K lists. Round costs were 26.390 ms for Full and 21.825 ms for FR32. Pooling times and round counts across the 8K lists gave a shared 21.149 ms cost, isolating the effect of list contents.

Within each family the winners were n-gram (2, 4), DSpark K3, DFlash2 K4 and EAGLE-3 K1. DFlash2 K4 and K5 differed by just 0.018 tokens/s. Calibration timings stay separate from the test.

We trained from scratch. Calibration predictions selected [epoch 8 and λ = 0.09798 tokens/ms](data/train/model.json). [Python and C++ decisions](data/train/validation.json) agreed in 163 development rounds including warm-up.

In a [separate calibration run](data/train/summary.json), Round reached 92.68 tokens/s, FR32 88.44 and Once 85.43. Once and Round agreed on all 60 first decisions. Round later switched in 53 responses. Its 4.80% improvement over FR32 was positive in all six blocks and exceeded the preselected 3% threshold. We [froze both test configurations](locked.json) without further changes.

## Inspecting a run

[runs.json](runs.json) identifies the ORX project, experiment, run, commit, modes, response counts, excluded attempts, checksums and log location on `research/qwen-retention`. A power interruption required repeating the first AR development block. Only the completed retry counts.

| Per-stage file | Contents |
|---|---|
| `stage.json`, `provenance.json` | Inputs, hashes, dependencies, hardware and executables |
| `responses.jsonl.gz` | Output IDs, stop reason, timings and counters per request |
| `servers.json.gz` | Startup, warm-up, host state and inclusion flags |
| `rounds.zip` | Proposals, estimates and vocabulary decisions in [trace format](../../evaluation/traces.py) |
| `summary.json` | Throughput and response counts by mode |

Model states and training matrices are outside the archive. NumPy and the saved records suffice for timing, agreement and routing checks. Quality scoring also needs the source tasks and tokenizer.
