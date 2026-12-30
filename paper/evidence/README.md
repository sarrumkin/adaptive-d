# Sources for the paper's measurements

The [paper calculator](../avr.py) reads each run directly from its results directory. The [HumanEval study](../../results/humaneval/README.md) at commit [`a1cefdc7`](https://github.com/sarrumkin/adaptive-d/commit/a1cefdc719ad073ff564b2f953539617fde54598) and the [DFlash2 study](../../results/dflash2/README.md) at commit [`f7b05047`](https://github.com/sarrumkin/adaptive-d/commit/f7b050479612060cb9663209e6502f94b2dcfc61) use the same Qwen HumanEval index. The test and Mixed panels share the [original Qwen index](../../results/dspark/data/panel.tsv).

The only measurement stored here is the compact LFM main workload extract. It contains all 1,200 records from the [archived experiment](https://github.com/sarrumkin/adaptive-d/tree/1fa0d98eaf54c9e604b785e68e487557640c06c0/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy). Run `python3 -m paper.panels` from the repository root with the research archive available to regenerate the extract. The [exporter](../panels.py) verifies the archive digest before extracting the counters, response IDs, stop reasons and timings.

| Measurement | Source | SHA-256 of stored bytes |
|---|---|---|
| [HumanEval index](../../evaluation/humaneval/panel.tsv) | Qwen | `5c343e5b392abe5a1efec867d9b1a671d7dfb6b4b452566948c930a859d6b963` |
| [HumanEval index](../../results/humaneval/lfm/lfm-panel.json) | LFM | `ebe72f417778615ad73f471d7bbdf6f6da9260c6398f769990f387a25d1d47ec` |
| [HumanEval responses](../../results/humaneval/qwen/responses.jsonl.gz) | Qwen | `b548cf8075aa9a39665564d67bf27c339d48d7bbed38a98819843c4fa46a8d9d` |
| [HumanEval responses](../../results/humaneval/lfm/responses.jsonl.gz) | LFM | `ba5bf435ffe6ec5072586f11b6008a518c19f558bcb8ca677e2a9052b1f05280` |
| [Joint responses](../../results/dflash2/data/test/responses.jsonl.gz) | Test | `c15d5bd467611bdb6d448b44f2d53c0194ccffc8542e506e0c4161d02de74b98` |
| [Joint responses](../../results/dflash2/data/mixed/responses.jsonl.gz) | Mixed | `0284ca9f4a683ec3cc3bc757091c91725c78a619b883ccd3f3af1ebf870c904a` |
| [Joint responses](../../results/dflash2/data/humaneval/responses.jsonl.gz) | HumanEval | `1c00dfdd8f4cda35792730d81869f007ff43f199b160fc2b5a640ea2a4a9ca09` |
| [LFM main responses](lfm-main.jsonl.gz) | Main | `eb081307ea742246da09e0cfc9beaa6449b867a374ad3c3eb1c84f784dbb6df6` |

## Runs and input selection

The raw ORX records retain the commit IDs from measurement time. The public commits below have the same source trees and use the author’s GitHub identity. Use the linked revisions to check out the code.

| Panel | ORX run | Recorded revision | Public source | Responses |
|---|---|---|---|---:|
| HumanEval on Qwen | `d45a82e3-f447-401e-9a0c-5b549046745f` | `5dcaf66` | [`9e9e8ee7`](https://github.com/sarrumkin/adaptive-d/commit/9e9e8ee7111c9edacc7d7b73754310f45dd16ec5) | 2,952 |
| HumanEval on LFM | `f50f8343-e904-4c8b-a421-312aca2b138b` | `1a91ac2` | [`7481506e`](https://github.com/sarrumkin/adaptive-d/commit/7481506e6889cd2a7501b1a3fae9dfb0426b5ddc) | 2,624 |
| Joint test and Mixed | `6f0ada43-833b-4ff1-acf8-93fdcf08dee7` | `8b02391` | [`e44562e5`](https://github.com/sarrumkin/adaptive-d/commit/e44562e5438e78a5b65c137b0b4f3d2056260cd5) | 3,600 and 192 |
| Joint HumanEval | `f6229d64-24c6-4dff-ada9-2a0ac3695c7c` | `3bfb207` | [`6018bc3c`](https://github.com/sarrumkin/adaptive-d/commit/6018bc3c9aa3f6d930e3968e5497288a3ac12661) | 3,280 |

The [DFlash2 run manifest](../../results/dflash2/runs.json) also records `10a3138` for the pilot and verification ([`4f41a1f7`](https://github.com/sarrumkin/adaptive-d/commit/4f41a1f742bf9226b4257081f7f94ccf73c435a3)) and `2d3d266` for labels, calibration and training ([`1c5cde53`](https://github.com/sarrumkin/adaptive-d/commit/1c5cde53d54545346c65e5fcea3a58ee6248f08b)).

The Qwen and LFM HumanEval runs measure Adaptive-DSpark. In the later DFlash2 runs, `round` means Adaptive-DFlash2 and `dspark_round` is a fresh measurement of Adaptive-DSpark. The fixed heads and `once` always belong to the same drafter as `round`. Each contrast uses methods from one file. Keep both passes and all responses, including both LFM divergences on HumanEval task 44.

HumanEval uses 164 Python tasks in 16 blocks, two passes and a 128-token cap. Excluding the model's training and calibration tasks leaves 134 for Qwen (24 training, 6 calibration excluded) and 147 for LFM (17 calibration excluded). Restricting the index to `history=unseen` leaves 68 and 114 tasks respectively. History refers to earlier project panels. It does not describe language model pretraining. HumanEval measures generation speed and output agreement with greedy AR. The generated programs were never executed.

The DFlash2 test uses 120 prompts in 12 blocks, with two passes and a 128-token cap. Its primary comparison uses all 120. The additional 108-prompt slice applies the paper's exclusion of `flores-es-de/` to every method in both passes. Mixed uses 12 separate prompts with a 512-token cap. These sets overlap with other evaluations and their sample counts must stay separate.

## Checks for HumanEval overlap

Tables 5 and 6 use the complete benchmark. The joint Qwen comparison on the remaining 134 tasks gives Adaptive-DSpark 168.98 tokens/s and Adaptive-DFlash2 167.19, compared with 162.38 for stock DFlash2. The gains over DFlash2 are 4.06% (95% CI 2.73% to 5.60%) and 2.96% (2.06% to 3.90%). The difference between the two adaptive methods is 1.07% (−0.20% to 2.50%). On 147 LFM tasks, Adaptive-DSpark reaches 96.27 tokens/s and FR32 reaches 96.19. These figures are computed by applying `human_sample` to the same runs that supply Tables 5 and 6.

The [earlier Qwen run](../../results/humaneval/qwen/README.md) included only Adaptive-DSpark among the adaptive variants. On the same 134 tasks it reached 156.62 tokens/s versus 154.12 for stock DFlash2. The table uses the joint run so both adaptive variants share their baseline.

## Recompute offline

Run the following from the repository root with Python and NumPy.

```sh
python3 paper/measure.py --check
python3 -m unittest discover -s tests -p test_avr.py
```

[Paired comparisons](../../evaluation/comparisons.py) pool output tokens after the first token of each response and server decode time. Each of 50,000 bootstrap draws resamples entire blocks with replacement using seed 20261228. Each block keeps both passes and all methods together. The 95% limits are the 2.5th and 97.5th percentiles. For continuously drafting methods, the paper reports mean acceptance length as one plus the total accepted draft tokens divided by the number of draft rounds.
