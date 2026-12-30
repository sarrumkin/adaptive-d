# Results

[Paper](../paper/main.pdf) · [Verify the numbers](../README.md#verify-the-paper) · [Reproduce a run](../evaluation/README.md) · [Sources and checksums](../paper/evidence/README.md)

## Paper results

The paper measures how quickly a target model generates a single response on an Apple M1 Pro. The main test combines translation, passage QA, math and code. HumanEval covers Python generation. Each value below is decode throughput in tokens per second over two passes.

| Table | Target | Workload | Adaptive-DSpark | Adaptive-DFlash2 | Source |
|---|---|---|---:|---:|---|
| 3 | Qwen3-1.7B | 108 prompts | **99.12** | 94.64 | [Joint run](dflash2/measurements.md#paper-subset) |
| 4 | LFM2.5-2.6B | 108 prompts | **76.14** | — | [LFM records](../paper/evidence/lfm-main.jsonl.gz) |
| 5 | Qwen3-1.7B | 164 HumanEval tasks | **171.74** | 169.79 | [Joint run](dflash2/measurements.md#full-humaneval) |
| 6 | LFM2.5-2.6B | 164 HumanEval tasks | **96.42** | — | [LFM run](humaneval/lfm/README.md#full-humaneval) |

On HumanEval, both adaptive drafters outperformed stock DFlash2 on Qwen, by 4.44% and 3.25% respectively. We found no public DFlash2 or EAGLE-3 checkpoint for LFM at the time of the study. All Qwen responses in these comparisons matched greedy autoregressive decoding (AR) in token IDs and stop reasons. On LFM, one task in each workload differed from AR. All outputs count toward throughput. We did not execute generated code or measure pass@1.

## Which experiment answers my question?

- **Which drafter was fastest on Qwen?** Use [dflash2/](dflash2/README.md). Both adaptive drafters and their stock baselines ran together. The [full registered test](dflash2/measurements.md#registered-test) and [108-prompt paper subset](dflash2/measurements.md#paper-subset) are reported separately.
- **Does changing the vocabulary help?** Use [dspark/](dspark/README.md) for the original DSpark controls and [dflash2/](dflash2/README.md) for the DFlash2 controls. On 108 prompts the router improved throughput over the fixed FR32 shortlist by 5.64% and 3.37% respectively. [Follow one response from explanation to Python and back](dspark/README.md#switching-vocabularies-within-a-response).
- **What happens when every prompt asks for Python?** Use [humaneval/](humaneval/README.md) for the separate DSpark study on both targets, including the subsets held out from router training and calibration. Table 5 uses the later [joint Qwen comparison](dflash2/measurements.md#full-humaneval).

## Reading the run files

The same method can appear at different speeds in separate runs. For example, Adaptive-DSpark reached 98.37 tokens/s in the [original DSpark study](dspark/subset.md) and 99.12 in the joint Qwen study. Only compare methods timed in the same run.

| Folder | `round` | `dspark_round` | Fixed heads and `once` |
|---|---|---|---|
| [dspark/](dspark/) | Adaptive-DSpark | — | DSpark |
| [dflash2/](dflash2/) | Adaptive-DFlash2 | Adaptive-DSpark | DFlash2 |
| [humaneval/](humaneval/) | Adaptive-DSpark | — | DSpark |

For every response, count output tokens after the first token, including a subsequent EOS. Divide their total by total decode seconds. The paper’s **speedup vs. AR** divides these rates within one run. **Tokens per check** (τ) equals one plus the number of accepted proposals divided by the number of draft rounds. A faster round can offset a small decrease in τ.

The original DSpark studies included 120 prompts per target. After inspecting the results we set aside the 12 Spanish-to-German translations because no German vocabulary was available. All question-answering prompts remain. The DFlash2 protocol specified the same subset as secondary before testing. The [protocols](../evaluation/protocols/README.md) and [paper measurement guide](../paper/README.md#verify-the-numbers) detail these choices.
