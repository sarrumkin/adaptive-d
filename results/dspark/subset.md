# Adaptive-DSpark on Qwen3-1.7B · 108 prompts

**Round** is Adaptive-DSpark. **Once** keeps the first router decision. This run supplies the DSpark controls for the paper. Table 3 compares both adaptive drafters in a [later joint run](../dflash2/measurements.md#paper-subset).

We separated the 12 Spanish-to-German FLORES translations after reviewing the [original 120-prompt test](measurements.md). All XQuAD questions remain. Each method uses the same nine prompts per block, 12 blocks and two passes (216 responses). The [calibrated settings](locked.json) and the separate Mixed test are unchanged.

Decode TPS pools output tokens after the first token of each response, including subsequent EOS, over server decode seconds. Response times include prompt processing and exclude startup and warm-up. The server handled one request at a time on an Apple M1 Pro.

| Method | TPS | vs AR | Pass 1 | Pass 2 | Mean s | P95 s | Sum s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR | 77.83 | 1.000× | 77.17 | 78.51 | 1.157 | 1.777 | 249.8 |
| n-gram (2, 4) | 96.65 | 1.242× | 95.79 | 97.51 | 0.959 | 1.602 | 207.2 |
| DSpark K3 | 78.13 | 1.004× | 77.47 | 78.80 | 1.154 | 2.469 | 249.3 |
| DFlash2 K4 | 88.53 | 1.137× | 87.77 | 89.30 | 1.035 | 2.216 | 223.6 |
| EAGLE-3 K1 | 71.72 | 0.921× | 71.05 | 72.41 | 1.269 | 2.064 | 274.0 |
| Full | 80.24 | 1.031× | 79.68 | 80.81 | 1.127 | 2.544 | 243.5 |
| FR32 | 93.12 | 1.196× | 92.53 | 93.72 | 0.991 | 2.109 | 214.0 |
| Russian | 74.51 | 0.957× | 74.17 | 74.84 | 1.203 | 2.100 | 259.9 |
| Python | 82.28 | 1.057× | 81.76 | 82.79 | 1.103 | 2.197 | 238.2 |
| Spanish | 74.28 | 0.954× | 73.70 | 74.87 | 1.206 | 2.097 | 260.5 |
| Once | 90.42 | 1.162× | 89.59 | 91.27 | 1.016 | 2.030 | 219.5 |
| Round | 98.37 | 1.264× | 97.70 | 99.05 | 0.945 | 1.976 | 204.2 |
| Round (Full + FR32) | 93.73 | 1.204× | 93.26 | 94.21 | 0.985 | 2.123 | 212.8 |
| Round (8K) | 91.84 | 1.180× | 91.30 | 92.39 | 1.003 | 2.014 | 216.6 |

## Paired comparisons

The [bootstrap](../../evaluation/comparisons.py) uses 50,000 resamples of 12 whole blocks (seed 20261228), keeping both passes and all methods together. Intervals describe this subset and do not account for its selection. Wins count blocks with higher pooled TPS for the first method.

| Comparison | TPS change | 95% CI (%) | Wins |
| --- | ---: | ---: | ---: |
| Round vs FR32 | +5.64% | +4.29 to +6.94 | 12/12 |
| Round vs n-gram (2, 4) | +1.78% | -1.90 to +5.82 | 7/12 |
| Round vs AR | +26.38% | +23.57 to +29.13 | 12/12 |
| Round vs DSpark K3 | +25.91% | +24.74 to +27.00 | 12/12 |
| Round vs DFlash2 K4 | +11.12% | +9.81 to +12.56 | 12/12 |
| Round vs EAGLE-3 K1 | +37.15% | +34.96 to +39.29 | 12/12 |
| Round vs Once | +8.79% | +6.55 to +10.97 | 12/12 |
| Round vs Round (Full + FR32) | +4.95% | +3.80 to +5.97 | 12/12 |
| Round (8K) vs Python | +11.63% | +9.98 to +13.28 | 12/12 |
| FR32 vs Full | +16.05% | +14.79 to +17.34 | 12/12 |

## Questions about a passage

Both language groups in XQuAD are unchanged. Each rate pools tokens and decode seconds across the two passes.

| XQuAD | Prompts | AR TPS | Round TPS | n-gram TPS |
| --- | ---: | ---: | ---: | ---: |
| Russian | 12 | 77.23 | 88.97 | 115.63 |
| German | 12 | 77.56 | 92.03 | 124.89 |
| Both | 24 | 77.44 | 90.91 | 121.40 |

## Where the difference comes from

The two rows partition the original test. To recover the full rate for a method, divide the combined token count by its combined decode time. The experiment included no German vocabulary head, so it cannot isolate the effect of adding one.

| Prompts | Responses per method | Round IDs | Round s | n-gram IDs | n-gram s | Round minus n-gram, s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Retained | 216 | 17086 | 173.689 | 17086 | 176.788 | -3.099 |
| Spanish → German | 24 | 2180 | 39.134 | 2180 | 27.803 | +11.331 |

Reproduce from the [recorded responses](data/test/responses.jsonl.gz) with `python3 -m evaluation.subset` from the repository root. See the [results overview](README.md).
