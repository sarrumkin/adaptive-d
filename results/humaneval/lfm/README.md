# HumanEval Python · LFM2.5-2.6B Q8_0

**Adaptive-DSpark did not meet the exact AR match criterion.** On 147 held-out tasks, Adaptive-DSpark changed decode throughput by **+7.08%** relative to Full (paired 95% CI from +6.24% to +7.96%). Adaptive-DSpark differed from AR in 2 responses by token sequence or stop reason.

ORX `f50f8343-e904-4c8b-a421-312aca2b138b`, commit `1a91ac2992d2886b600aa17cefc2e7b411b3e04a`, Apple M1 Pro, Metal. Two passes with a 128-token cap. Decode time starts after the first token. Response time includes prompt processing. We exclude loading and warm-up, retain all responses in throughput and do not execute generated code.

The held-out comparison above is primary. Other intervals are descriptive. Paired resampling keeps both passes of each of the 16 blocks together. Subsets overlap.

## Excluding router training and calibration tasks

Each method completed 147 tasks twice for 294 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 96.27 | 96.31 | 96.23 | 1.766 | 1.127 | 50 | 2 / 0 / 2 |
| FR32 | 96.19 | 96.12 | 96.26 | 1.764 | 1.128 | 50 | 2 / 0 / 2 |
| Route once | 94.59 | 94.63 | 94.55 | 1.735 | 1.142 | 50 | 2 / 0 / 2 |
| Python 8K | 94.10 | 94.09 | 94.11 | 1.726 | 1.146 | 50 | 2 / 0 / 2 |
| Full | 89.91 | 89.87 | 89.95 | 1.649 | 1.187 | 50 | 2 / 0 / 2 |
| DSpark K4 | 86.68 | 86.62 | 86.73 | 1.590 | 1.221 | 50 | 2 / 0 / 2 |
| n-gram (2, 4) | 58.38 | 58.37 | 58.39 | 1.071 | 1.660 | 50 | 2 / 0 / 2 |
| AR | 54.51 | 54.52 | 54.51 | 1.000 | 1.759 | 50 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +76.60% | +71.87% … +81.31% | 16/16 |
| n-gram (2, 4) | +64.91% | +59.82% … +69.99% | 16/16 |
| DSpark K4 | +11.07% | +10.23% … +11.95% | 16/16 |
| Full | +7.08% | +6.24% … +7.96% | 16/16 |
| FR32 | +0.09% | -0.35% … +0.55% | 7/16 |
| Python 8K | +2.31% | +0.82% … +3.88% | 12/16 |
| Route once | +1.78% | +0.58% … +3.08% | 12/16 |

Adaptive-DSpark switched vocabularies 2590 times in 294 of 294 responses. It chose Python in 2374 of 6396 rounds. The target accepted 17526 of 25478 proposed tokens.

## Full HumanEval

Each method completed 164 tasks twice for 328 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 96.42 | 96.46 | 96.39 | 1.769 | 1.118 | 50 | 2 / 0 / 2 |
| FR32 | 96.33 | 96.27 | 96.39 | 1.767 | 1.119 | 50 | 2 / 0 / 2 |
| Route once | 94.69 | 94.73 | 94.65 | 1.737 | 1.133 | 50 | 2 / 0 / 2 |
| Python 8K | 94.16 | 94.16 | 94.16 | 1.727 | 1.138 | 50 | 2 / 0 / 2 |
| Full | 89.94 | 89.90 | 89.98 | 1.650 | 1.178 | 50 | 2 / 0 / 2 |
| DSpark K4 | 86.71 | 86.66 | 86.76 | 1.590 | 1.212 | 50 | 2 / 0 / 2 |
| n-gram (2, 4) | 58.43 | 58.42 | 58.44 | 1.072 | 1.647 | 50 | 2 / 0 / 2 |
| AR | 54.52 | 54.52 | 54.52 | 1.000 | 1.745 | 50 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +76.87% | +72.66% … +81.29% | 16/16 |
| n-gram (2, 4) | +65.03% | +59.94% … +69.87% | 16/16 |
| DSpark K4 | +11.21% | +10.45% … +12.00% | 16/16 |
| Full | +7.21% | +6.48% … +8.00% | 16/16 |
| FR32 | +0.10% | -0.32% … +0.54% | 7/16 |
| Python 8K | +2.41% | +0.98% … +3.89% | 13/16 |
| Route once | +1.83% | +0.69% … +3.04% | 13/16 |

Adaptive-DSpark switched vocabularies 2836 times in 328 of 328 responses. It chose Python in 2586 of 7060 rounds. The target accepted 19394 of 28134 proposed tokens.

## No overlap with documented prior panels

Each method completed 114 tasks twice for 228 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 96.36 | 96.40 | 96.33 | 1.768 | 1.129 | 38 | 2 / 0 / 2 |
| FR32 | 95.97 | 95.91 | 96.04 | 1.760 | 1.133 | 38 | 2 / 0 / 2 |
| Route once | 94.65 | 94.69 | 94.61 | 1.736 | 1.145 | 38 | 2 / 0 / 2 |
| Python 8K | 94.21 | 94.21 | 94.22 | 1.728 | 1.149 | 38 | 2 / 0 / 2 |
| Full | 89.55 | 89.50 | 89.60 | 1.643 | 1.194 | 38 | 2 / 0 / 2 |
| DSpark K4 | 86.34 | 86.28 | 86.40 | 1.584 | 1.229 | 38 | 2 / 0 / 2 |
| n-gram (2, 4) | 58.07 | 58.06 | 58.08 | 1.065 | 1.678 | 38 | 2 / 0 / 2 |
| AR | 54.52 | 54.53 | 54.51 | 1.000 | 1.770 | 38 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +76.76% | +71.73% … +81.61% | 16/16 |
| n-gram (2, 4) | +65.95% | +60.94% … +71.54% | 16/16 |
| DSpark K4 | +11.62% | +10.59% … +12.59% | 16/16 |
| Full | +7.61% | +6.60% … +8.59% | 16/16 |
| FR32 | +0.41% | -0.04% … +0.91% | 10/16 |
| Python 8K | +2.28% | +0.59% … +4.22% | 11/16 |
| Route once | +1.81% | +0.52% … +3.28% | 11/16 |

Adaptive-DSpark switched vocabularies 2020 times in 228 of 228 responses. It chose Python in 1836 of 5014 rounds. The target accepted 13748 of 19968 proposed tokens.

## Held out for both target models

Each method completed 122 tasks twice for 244 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FR32 | 96.46 | 96.39 | 96.52 | 1.769 | 1.135 | 44 | 2 / 0 / 2 |
| Adaptive-DSpark | 96.32 | 96.35 | 96.28 | 1.767 | 1.136 | 44 | 2 / 0 / 2 |
| Route once | 94.50 | 94.55 | 94.44 | 1.733 | 1.153 | 44 | 2 / 0 / 2 |
| Python 8K | 94.16 | 94.14 | 94.18 | 1.727 | 1.156 | 44 | 2 / 0 / 2 |
| Full | 90.23 | 90.20 | 90.27 | 1.655 | 1.194 | 44 | 2 / 0 / 2 |
| DSpark K4 | 87.00 | 86.94 | 87.06 | 1.596 | 1.228 | 44 | 2 / 0 / 2 |
| n-gram (2, 4) | 57.95 | 57.94 | 57.97 | 1.063 | 1.684 | 44 | 2 / 0 / 2 |
| AR | 54.52 | 54.53 | 54.51 | 1.000 | 1.773 | 44 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +76.66% | +71.76% … +81.69% | 16/16 |
| n-gram (2, 4) | +66.20% | +60.01% … +72.17% | 16/16 |
| DSpark K4 | +10.71% | +9.92% … +11.61% | 16/16 |
| Full | +6.74% | +5.94% … +7.66% | 16/16 |
| FR32 | -0.14% | -0.62% … +0.35% | 5/16 |
| Python 8K | +2.29% | +0.76% … +3.88% | 12/16 |
| Route once | +1.93% | +0.78% … +2.99% | 14/16 |

Adaptive-DSpark switched vocabularies 2170 times in 244 of 244 responses. It chose Python in 2014 of 5342 rounds. The target accepted 14648 of 21276 proposed tokens.

## Excluding only LFM v2.0 calibration tasks

Each method completed 152 tasks twice for 304 responses. The last column counts differences in token IDs, stop reasons and either of the two.

| Method | Tokens/s | Pass 1 | Pass 2 | × AR | Mean response, s | At limit | AR differences, IDs / stop / either |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive-DSpark | 96.31 | 96.35 | 96.27 | 1.767 | 1.124 | 50 | 2 / 0 / 2 |
| FR32 | 96.27 | 96.21 | 96.34 | 1.766 | 1.125 | 50 | 2 / 0 / 2 |
| Route once | 94.68 | 94.72 | 94.64 | 1.737 | 1.139 | 50 | 2 / 0 / 2 |
| Python 8K | 94.27 | 94.27 | 94.27 | 1.729 | 1.142 | 50 | 2 / 0 / 2 |
| Full | 89.87 | 89.83 | 89.91 | 1.649 | 1.185 | 50 | 2 / 0 / 2 |
| DSpark K4 | 86.64 | 86.58 | 86.69 | 1.589 | 1.218 | 50 | 2 / 0 / 2 |
| n-gram (2, 4) | 58.29 | 58.28 | 58.30 | 1.069 | 1.659 | 50 | 2 / 0 / 2 |
| AR | 54.52 | 54.52 | 54.51 | 1.000 | 1.755 | 50 | 0 / 0 / 0 |

| Adaptive-DSpark vs. | TPS change | Paired 95% CI | Blocks won |
| --- | ---: | ---: | ---: |
| AR | +76.66% | +72.06% … +81.30% | 16/16 |
| n-gram (2, 4) | +65.22% | +60.16% … +70.18% | 16/16 |
| DSpark K4 | +11.16% | +10.37% … +11.98% | 16/16 |
| Full | +7.17% | +6.39% … +7.99% | 16/16 |
| FR32 | +0.04% | -0.39% … +0.50% | 7/16 |
| Python 8K | +2.16% | +0.72% … +3.69% | 12/16 |
| Route once | +1.72% | +0.57% … +2.98% | 12/16 |

Adaptive-DSpark switched vocabularies 2662 times in 304 of 304 responses. It chose Python in 2452 of 6592 rounds. The target accepted 18074 of 26262 proposed tokens.

## n-gram (2, 4) differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID

## DSpark K4 differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID

## Full differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID

## FR32 differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID

## Python 8K differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID

## Route once differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID

## Adaptive-DSpark differences from AR

- humaneval-py/44, pass 1, ID
- humaneval-py/44, pass 2, ID
