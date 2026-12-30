# v2.1 · Dynamic Verification

The separate `release/v2.1` branch at [`136acebc`](https://github.com/sarrumkin/adaptive-d/commit/136acebc3363b853487ae948bb59b98eb2de5936) provides an experimental LFM mode, `--verification dynamic`. After the vocabulary decision, a scheduler uses predictions from the same network to check one to four proposed tokens. This requires no retraining.

We compared three settings of the same router on eight long Russian prompts without code.

| Mode | Decode tokens/s | Mean response time |
|---|---:|---:|
| v2.0 · L4 | 65.19 | 28.69 s |
| v2.0 · L2 | 71.13 | 26.33 s |
| v2.1 · Dynamic | 72.60 | 25.81 s |

Dynamic verification gained **2.06% over L2** (95% CI +0.83% to +3.51%) and won seven of eight pairs. We selected L2 on separate calibration prompts. The estimate fell short of the 3% target. A single pass cannot establish timing repeatability.

For each setting, one of eight responses differed from greedy AR in token IDs. All stop reasons matched. No response passed every content check.

[All versions](../../README.md#versions) · [Baseline v2.0](../v2.0/README.md)

[Original release notes, code and measurements](https://github.com/sarrumkin/adaptive-d/blob/research-archive/experiments/adaptive-dspark/versions/v2.1/README.md)
