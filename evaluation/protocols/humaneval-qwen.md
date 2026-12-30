# Does Adaptive-DSpark speed up Python generation on HumanEval?

[Protocol archive](README.md#provenance) · [Results](../../results/humaneval/qwen/README.md) · [Reproduction](../humaneval/README.md)

When all prompts ask for Python, we can pick a compact code vocabulary in advance. Does choosing again before every draft still pay off? Which method returns the same Qwen output fastest?

## Methods

The same **Qwen3-1.7B Q8_0** makes the final decision about every token with its full vocabulary. Each drafter proposes a continuation for Qwen to verify. K is the maximum number of proposals per round. All three neural drafters use Q8_0 for this Qwen target. [The asset manifest](../../artifacts/assets.json) lists weights and checksums.

| Mode | Draft construction | Question | Earlier tokens/s |
|---|---|---|---:|
| AR | Qwen generates one token at a time | Reference speed and exact output | 77.85 |
| n-gram (2, 4) | Look up the last two tokens in context, copy up to four following tokens, min-hits 1 | Is simple copying enough? | 143.30 |
| DSpark K3 | Stock Qwen3-1.7B-DSpark | What is the effect of the complete DSpark modification? | 136.05 |
| DFlash2 K4 | Qwen3-1.7B-DFlash2 | Can we beat the fastest external drafter on the previous 12 tasks? | 173.27 |
| EAGLE-3 K1 | Qwen3-1.7B_eagle3 | How does another trained drafter perform? | 94.65 |
| **FR32** | DSpark K4 with 32,768 frequent tokens | Does routing beat the fixed winner of general calibration? | 169.65 |
| Python 8K | DSpark K4 with 8,192 code tokens | Is knowing the workload is Python enough? | 178.25 |
| Once | DSpark K4 chooses a vocabulary at the start of each answer | Does reconsidering the choice help? | 181.21 |
| **Adaptive-DSpark Round** | DSpark K4 chooses before each draft block | Method under study | **186.78** |

The earlier rates come from [two passes on 12 Python tasks](../../results/dspark/data/test/responses.jsonl.gz) with ID prefix `humaneval-py/`. Five of 12 responses reached the cap on each pass. This small panel cannot establish whole-benchmark results. Exclude its timings from the new run.

FR32, Python 8K, Once and Round use the same K4/L4 engine with up to four proposals verified. Once and Round choose among Full (151,936), FR32 and three 8,192-token lists for Russian, Python and Spanish. The router receives no task label. Retain the [earlier settings](../../results/dspark/locked.json), including epoch 8, weights, costs and λ. Freeze all training and parameter choices before HumanEval. The comparison with stock DSpark K3 changes several settings at once. Round vs. Once isolates the value of repeated decisions.

## Tasks

For each original HumanEval Python ID, request a complete function without explanation. Use only the signature, description and examples in the prompt field. Exclude the canonical solution and hidden tests. A single run supplies three overlapping subsets.

| Subset | Tasks | Responses per method across two passes | Role |
|---|---:|---:|---|
| Outside router training and calibration | **134** | **268** | Primary speed conclusion |
| Full HumanEval Python | 164 | 328 | Reproducible summary on the standard set |
| No overlap with any documented panel | 68 | 136 | Robustness on previously unmeasured IDs in this project |

Of 164 tasks, 24 appeared in training and six in calibration. Of the remaining 134, 12 appeared in the [latest test](../../results/dspark/data/panel.tsv) with IDs 0, 12, 16, 29, 36, 37, 44, 52, 60, 68, 84 and 135. Another 54 occurred in the [archive](../data/previous.tsv), including 12 in test, 30 in replication and 12 in cutoff. The archive repeats the same training and calibration tasks. Count Python and JavaScript versions as one ID. Project history cannot identify the pretraining data of Qwen or its drafters.

The [index](../humaneval/panel.tsv) fixes all 164 IDs, history, order, text digests and input token digests. The [generator](../humaneval/panel.py) checks the source archive against its [digest](../data/sources.json) and checks 42 common inputs against current training, calibration and test prompts. The following instruction precedes the original prompt, separated by two newlines.

```text
Implement this Python function. Return the complete function only, with no explanation.
```

## Decision criteria

The primary comparison is **Round vs. FR32 on 134 tasks**. Check throughput and require AR agreement. For example, 187 tokens/s for Round and 170 for FR32 would mean a 10% gain. This example sets no minimum threshold.

| Observation | Interpretation |
|---|---|
| Paired 95% interval wholly above zero and Round matches AR | Confirmed gain over FR32 on this subset |
| Interval contains zero | Direction remains uncertain even with a higher mean |
| Entire interval below zero | Round loses to FR32 |
| Round beats FR32 but trails Python 8K | A fixed code vocabulary is preferable for a Python-only queue |
| Round beats FR32 with an unclear difference from Once | Benefit of repeated decisions remains unresolved |
| Round also clearly beats Python 8K, Once and DFlash2 | Strong practical evidence for adaptation on this machine |
| Any token or stop difference | Do not claim exact AR agreement for that method. Report the ID, pass and type of difference. Retain every observation. |

Separately measure speedup over AR and response latency. A win over FR32 alone cannot establish superiority over other drafters. All secondary comparisons are descriptive with no multiplicity correction. Report differences between subsets and passes. Use the 68-task subset for robustness and keep the 134-task set primary.

## Measurement

1. Use local ORX on one Apple M1 Pro with 16 GiB, Metal and AC power. Use the [previous build](../../results/dspark/data/test/provenance.json) of llama.cpp `7b923e60af99239b876f33c192b736623ab573cf`. Verify build, model, vocabulary and router digests. Check all modes on one separate calibration Python task before timing.
2. Run one request in a single slot with a 2,048-token context, no context shifting, prefix reuse or prompt caching. Use flash attention, GPU layers, one thread per CPU option, Qwen3 with thinking disabled, greedy generation and seed 42. Stop at EOS or 128 tokens and count length-limited outputs. We do not execute code or estimate pass@1. Matching AR cannot establish which functions pass tests.
3. Within each history category, sort IDs by the SHA-256 digest of `20261228/humaneval/{number}`. Assign them round-robin to 16 blocks of 10–11 tasks each and sort within each block by the same digest. Use a fresh server and a warm-up of up to 24 tokens for each block and method. Start in the table order, rotate left by `floor(b × 9 / 16)` for zero-based block b and reverse that order on pass two. Keep input order fixed. This gives 2,952 measured responses over 288 series, excluding warm-up and prechecks.
4. Check AC power, memory pressure and CPU limits before and after each series. On infrastructure failure, repeat the entire series for that method and retain all attempts. Require a complete matrix. Match token IDs and stop reasons with AR by task and pass.
5. Divide total output length after each response’s first token by total server decode seconds. Count subsequent EOS, routing and verification. Exclude loading, warm-up and prompt processing. Separately report response time from sending the request to parsing the final response.
6. Gain is `100 × (Round TPS / comparison TPS − 1)`. For each subset recompute the pooled throughput ratio in 50,000 paired resamples of 16 blocks with replacement, seed 20261228. Keep both passes and every method of each block together. Use the 2.5th and 97.5th percentiles as interval bounds. Also report speed per pass, proposal acceptance rate and vocabulary switching frequency.
