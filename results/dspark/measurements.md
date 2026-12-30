# Original Adaptive-DSpark study on Qwen3-1.7B

**Round** is Adaptive-DSpark. **Once** keeps the first router decision. Full uses the full vocabulary in the same DSpark K4 engine. See the [joint Qwen study](../../results/dflash2/README.md) for Adaptive-DFlash2.

Calibration selected **FR32** as Fixed and **Python** as the best fixed 8K head. These choices are shared across tasks and held-out panels.

Decode TPS pools output IDs after the first token, including subsequent EOS, over the server's decode seconds. Response time spans submission through parsing of the complete HTTP response. The sum excludes startup and warm-up. One request was active at a time.

The paired bootstrap resamples 12 blocks, keeping both passes together. A win means the first method had higher pooled TPS in that block. Only Round versus Fixed on the main test is primary. The remaining intervals are descriptive.

## Main test

240 responses per method across two passes. Mean server startup 1.206 s and warm-up 0.362 s across the panel.

| Method | TPS | vs AR | Pass 1 | Pass 2 | Mean s | P95 s | Sum s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 77.83 | 1.000× | 77.16 | 78.52 | 1.168 | 1.777 | 280.3 |
| n-gram (2, 4) | 94.17 | 1.210× | 93.34 | 95.01 | 0.989 | 1.660 | 237.5 |
| DSpark K3 | 72.27 | 0.928× | 71.65 | 72.90 | 1.249 | 2.569 | 299.7 |
| DFlash2 K4 | 81.23 | 1.044× | 80.66 | 81.81 | 1.126 | 2.343 | 270.3 |
| EAGLE-3 K1 | 70.04 | 0.900× | 69.40 | 70.69 | 1.306 | 2.169 | 313.5 |
| Full | 73.75 | 0.948× | 73.26 | 74.26 | 1.226 | 2.577 | 294.3 |
| FR32 | 86.33 | 1.109× | 85.78 | 86.88 | 1.068 | 2.165 | 256.2 |
| Russian | 71.63 | 0.920× | 71.32 | 71.94 | 1.258 | 2.221 | 302.0 |
| Python | 77.97 | 1.002× | 77.51 | 78.44 | 1.167 | 2.251 | 280.1 |
| Spanish | 71.59 | 0.920× | 71.03 | 72.16 | 1.259 | 2.257 | 302.1 |
| Once | 84.51 | 1.086× | 83.76 | 85.26 | 1.088 | 2.229 | 261.0 |
| Round | 90.53 | 1.163× | 89.93 | 91.13 | 1.024 | 2.079 | 245.8 |
| Round (Full + FR32) | 86.68 | 1.114× | 86.24 | 87.12 | 1.064 | 2.177 | 255.3 |
| Round (8K) | 85.58 | 1.099× | 85.09 | 86.07 | 1.076 | 2.151 | 258.2 |

| Comparison | TPS change | 95% CI (%) | Wins |
| --- | ---: | ---: | ---: |
| Round vs FR32 | +4.86% | +3.80 to +5.83 | 12/12 |
| Round vs Once | +7.12% | +5.22 to +8.92 | 12/12 |
| Round vs Round (Full + FR32) | +4.44% | +3.46 to +5.25 | 12/12 |
| Round (8K) vs Python | +9.75% | +8.38 to +11.14 | 12/12 |
| Round vs AR | +16.31% | +13.68 to +19.07 | 12/12 |
| FR32 vs AR | +10.91% | +8.08 to +14.16 | 12/12 |
| Round vs DSpark K3 | +25.26% | +24.25 to +26.22 | 12/12 |
| FR32 vs DSpark K3 | +19.45% | +18.13 to +20.82 | 12/12 |
| Round vs DFlash2 K4 | +11.44% | +10.38 to +12.62 | 12/12 |
| FR32 vs DFlash2 K4 | +6.27% | +5.38 to +7.18 | 12/12 |
| Round vs EAGLE-3 K1 | +29.25% | +27.19 to +31.31 | 12/12 |
| FR32 vs EAGLE-3 K1 | +23.26% | +20.81 to +25.98 | 12/12 |
| Round vs n-gram (2, 4) | -3.87% | -7.10 to -0.22 | 4/12 |
| FR32 vs n-gram (2, 4) | -8.33% | -11.55 to -4.36 | 1/12 |
| FR32 vs Full | +17.05% | +16.03 to +18.09 | 12/12 |
| Russian vs Full | -2.88% | -5.79 to +0.00 | 4/12 |
| Python vs Full | +5.72% | +3.76 to +7.89 | 12/12 |
| Spanish vs Full | -2.94% | -5.46 to -0.36 | 4/12 |

### Drafts and outputs

Mismatch counts use the paired greedy AR response on the same pass. All responses contribute to speed, including divergent ones.

| Method | Counted IDs | Decode s | Accepted / proposed | Different IDs | Different stop | Either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 19266 | 247.527 | — | 0 | 0 | 0 |
| n-gram (2, 4) | 19266 | 204.591 | 4378 / 11508 | 0 | 0 | 0 |
| DSpark K3 | 19266 | 266.589 | 8632 / 31766 | 0 | 0 | 0 |
| DFlash2 K4 | 19266 | 237.166 | 9074 / 40590 | 0 | 0 | 0 |
| EAGLE-3 K1 | 19266 | 275.076 | 4962 / 14360 | 0 | 0 | 0 |
| Full | 19266 | 261.218 | 9002 / 40836 | 0 | 0 | 0 |
| FR32 | 19266 | 223.176 | 8570 / 42556 | 0 | 0 | 0 |
| Russian | 19266 | 268.965 | 5792 / 53556 | 0 | 0 | 0 |
| Python | 19266 | 247.088 | 6884 / 49280 | 0 | 0 | 0 |
| Spanish | 19266 | 269.119 | 5800 / 53534 | 0 | 0 | 0 |
| Once | 19266 | 227.983 | 8004 / 44772 | 0 | 0 | 0 |
| Round | 19266 | 212.823 | 8878 / 41338 | 0 | 0 | 0 |
| Round (Full + FR32) | 19266 | 222.270 | 8804 / 41628 | 0 | 0 | 0 |
| Round (8K) | 19266 | 225.133 | 8082 / 44510 | 0 | 0 | 0 |

### Routing

Head columns count actual rounds over both passes. A response with a switch used at least two heads.

| Method | Full | FR32 | Russian | Python | Spanish | Switches | Responses with a switch | µs/round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Once | 226 | 1494 | 3994 | 2216 | 3306 | 0 | 0/240 | 3.2 |
| Round | 372 | 1876 | 3308 | 1504 | 3312 | 3358 | 210/240 | 114.8 |
| Round (Full + FR32) | 566 | 9878 | 0 | 0 | 0 | 854 | 148/240 | 113.5 |
| Round (8K) | 0 | 0 | 3932 | 3292 | 3944 | 2800 | 194/240 | 113.3 |

Decision time includes reading the target state, features and the MLP. Once records zero for rounds that reuse its first decision.

#### Round choices by workload

Counts describe the observed decisions. Language direction and task labels come from the input index after decoding and are never passed to the router.

| Workload | Full | FR32 | Russian | Python | Spanish |
| --- | ---: | ---: | ---: | ---: | ---: |
| flores-en-ru | 0 | 4 | 1818 | 28 | 18 |
| flores-es-de | 6 | 184 | 300 | 326 | 1126 |
| flores-ru-es | 0 | 18 | 144 | 80 | 1364 |
| humaneval-py | 48 | 118 | 4 | 440 | 28 |
| mgsm-es | 132 | 168 | 50 | 108 | 538 |
| mgsm-ja | 86 | 842 | 46 | 192 | 66 |
| mgsm-ru | 52 | 130 | 748 | 134 | 78 |
| multiple-js | 24 | 234 | 2 | 184 | 16 |
| xquad-de | 24 | 176 | 16 | 12 | 78 |
| xquad-ru | 0 | 2 | 180 | 0 | 0 |

#### Mean accepted draft tokens per verification

| Task | Fixed (FR32) | Once | Round |
| --- | ---: | ---: | ---: |
| Translation | 0.16 | 0.16 | 0.16 |
| QA | 0.92 | 0.93 | 0.96 |
| Math | 1.25 | 0.92 | 1.38 |
| Code | 2.42 | 2.53 | 2.63 |

### Task checks

First pass only. Code checks do not execute model outputs.

| Method | Mean sentence chrF2 | QA exact | Math exact | Code syntax + name |
| --- | ---: | ---: | ---: | ---: |
| AR | 46.26 | 4/24 | 12/36 | 17/24 |
| n-gram (2, 4) | 46.26 | 4/24 | 12/36 | 17/24 |
| DSpark K3 | 46.26 | 4/24 | 12/36 | 17/24 |
| DFlash2 K4 | 46.26 | 4/24 | 12/36 | 17/24 |
| EAGLE-3 K1 | 46.26 | 4/24 | 12/36 | 17/24 |
| Full | 46.26 | 4/24 | 12/36 | 17/24 |
| FR32 | 46.26 | 4/24 | 12/36 | 17/24 |
| Russian | 46.26 | 4/24 | 12/36 | 17/24 |
| Python | 46.26 | 4/24 | 12/36 | 17/24 |
| Spanish | 46.26 | 4/24 | 12/36 | 17/24 |
| Once | 46.26 | 4/24 | 12/36 | 17/24 |
| Round | 46.26 | 4/24 | 12/36 | 17/24 |
| Round (Full + FR32) | 46.26 | 4/24 | 12/36 | 17/24 |
| Round (8K) | 46.26 | 4/24 | 12/36 | 17/24 |

## Mixed

24 responses per method across two passes. Mean server startup 1.138 s and warm-up 0.366 s across the panel.

| Method | TPS | vs AR | Pass 1 | Pass 2 | Mean s | P95 s | Sum s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 78.00 | 1.000× | 78.01 | 77.99 | 4.648 | 6.742 | 111.5 |
| FR32 | 107.50 | 1.378× | 107.64 | 107.36 | 3.420 | 4.567 | 82.1 |
| Python | 97.17 | 1.246× | 97.27 | 97.07 | 3.765 | 4.861 | 90.4 |
| Once | 94.98 | 1.218× | 94.95 | 95.01 | 3.848 | 5.126 | 92.3 |
| Round | 111.86 | 1.434× | 111.93 | 111.79 | 3.293 | 4.507 | 79.0 |
| Round (Full + FR32) | 109.98 | 1.410× | 109.99 | 109.98 | 3.346 | 4.508 | 80.3 |
| Round (8K) | 106.20 | 1.362× | 106.41 | 106.00 | 3.460 | 4.740 | 83.0 |

| Comparison | TPS change | 95% CI (%) | Wins |
| --- | ---: | ---: | ---: |
| Round vs FR32 | +4.05% | +1.64 to +7.28 | 11/12 |
| Round vs Once | +17.77% | +13.14 to +23.61 | 12/12 |
| Round vs Round (Full + FR32) | +1.71% | +0.64 to +3.04 | 9/12 |
| Round (8K) vs Python | +9.29% | +5.00 to +14.09 | 11/12 |
| Round vs AR | +43.41% | +35.75 to +51.14 | 12/12 |
| FR32 vs AR | +37.82% | +30.02 to +45.91 | 12/12 |

### Drafts and outputs

Mismatch counts use the paired greedy AR response on the same pass. All responses contribute to speed, including divergent ones.

| Method | Counted IDs | Decode s | Accepted / proposed | Different IDs | Different stop | Either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 8378 | 107.410 | — | 0 | 0 | 0 |
| FR32 | 8378 | 77.933 | 4662 / 14846 | 0 | 0 | 0 |
| Python | 8378 | 86.220 | 4084 / 17160 | 0 | 0 | 0 |
| Once | 8378 | 88.210 | 4458 / 15674 | 0 | 0 | 0 |
| Round | 8378 | 74.898 | 4820 / 14228 | 0 | 0 | 0 |
| Round (Full + FR32) | 8378 | 76.176 | 4912 / 13844 | 0 | 0 | 0 |
| Round (8K) | 8378 | 78.888 | 4478 / 15592 | 0 | 0 | 0 |

### Routing

Head columns count actual rounds over both passes. A response with a switch used at least two heads.

| Method | Full | FR32 | Russian | Python | Spanish | Switches | Responses with a switch | µs/round |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Once | 1730 | 0 | 2190 | 0 | 0 | 0 | 0/24 | 0.9 |
| Round | 418 | 674 | 926 | 648 | 892 | 1720 | 24/24 | 107.4 |
| Round (Full + FR32) | 658 | 2804 | 0 | 0 | 0 | 788 | 24/24 | 110.9 |
| Round (8K) | 0 | 0 | 1122 | 1472 | 1306 | 1224 | 24/24 | 111.4 |

Decision time includes reading the target state, features and the MLP. Once records zero for rounds that reuse its first decision.

### Task checks

First pass only. Code checks do not execute model outputs.

A structural pass requires letters on both sides of one Python block and a parseable function with the requested name. Language, meaning and behavior on example inputs are unchecked.

| Method | Text, Python function, text |
| --- | ---: |
| AR | 11/12 |
| FR32 | 11/12 |
| Python | 11/12 |
| Once | 11/12 |
| Round | 11/12 |
| Round (Full + FR32) | 11/12 |
| Round (8K) | 11/12 |

#### Round decisions by response section

First pass only. The first position after each anchor determines the section. One pair of fences defines the code span even if a structural check fails. Ambiguous fences and out-of-range positions remain unclassified.

| Section | Full | FR32 | Russian | Python | Spanish |
| --- | ---: | ---: | ---: | ---: | ---: |
| explanation | 53 | 47 | 224 | 22 | 215 |
| code | 30 | 75 | 0 | 84 | 12 |
| walkthrough | 117 | 184 | 179 | 184 | 214 |
| unclassified | 9 | 31 | 60 | 34 | 5 |

## Calibration checks

These estimates use six tuning blocks and one pass. The stock comparison and the live policy checks were separate runs.

| Comparison | TPS change | 95% CI (%) | Wins |
| --- | ---: | ---: | ---: |
| Full vs DSpark K4 | +4.73% | +3.00 to +6.32 | 6/6 |
| Round vs FR32 | +4.80% | +2.28 to +7.77 | 6/6 |
| Round vs Once | +8.49% | +5.27 to +11.65 | 6/6 |
| Round vs Round (Full + FR32) | +2.20% | +1.66 to +2.94 | 6/6 |

[Audited summary](summary.json) · [Protocol](../../evaluation/protocols/dspark.md) · [Reproduction](../../evaluation/README.md)
