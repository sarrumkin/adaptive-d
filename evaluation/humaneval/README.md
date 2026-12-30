# HumanEval Python on Apple Silicon

[Results](../../results/humaneval/README.md) · [Qwen protocol](../protocols/humaneval-qwen.md) · [LFM protocol](../protocols/humaneval-lfm.md) · [Prompt order](panel.tsv) · [LFM task history](lfm-history.json)

These two runs test **Adaptive-DSpark** on Qwen and LFM. For both adaptive drafters on Qwen, see the [joint DFlash2 study](../dflash2/README.md). The benchmark measures generation throughput and agreement with greedy decoding. We did not execute generated code.

## Check existing results

Use Python 3.12 and NumPy from the repository root. Tests for the run writer also use `tokenizers`.

```sh
python3 -m unittest discover -s tests -p 'test_humaneval*.py'
python3 -m evaluation.humaneval.results results/humaneval/qwen
python3 -m evaluation.humaneval.results results/humaneval/lfm
python3 -m evaluation.humaneval.analyze results/humaneval/lfm --extra
```

[The verifier](results.py) checks the schedule, server records, measurement conditions, subsets, asset identities and recomputed intervals. Each release folder includes responses, timings, an unscored precheck, round decisions, input and binary versions, paired estimates and checksums. The raw attempts remain in the corresponding ORX run directory.

- `summary.json` contains three predefined subsets. `additional.json` adds the common subset and, for LFM, the v2.0 exclusion rule.
- `differences` lists every departure from AR by task and pass.
- We check EOS against the final token independently of AR. Qwen uses 151643 and 151645. LFM uses 124895 and 124900. A response stopped at the limit must contain none of its model’s EOS IDs.

For a descriptive estimate from a single completed pass, use a fresh destination for each pass. The primary comparison pools both.

```sh
python3 -m evaluation.humaneval.by_pass results/humaneval/qwen 1 build/qwen-first
python3 -m evaluation.humaneval.by_pass results/humaneval/qwen 2 build/qwen-second
```

## Prepare an independent run

The input archive uses the [pinned HumanEval source and SHA-256 digest](../data/sources.json). To work offline, place it in `build/humaneval/HumanEval.jsonl.gz` inside the snapshot or pass `--source /path/to/HumanEval.jsonl.gz`. Set `ADAPTIVE_CACHE` in the ORX launch environment to the absolute path of the prepared build directory. The scripts use the current checkout’s `build/` by default and read the model cache without modifying it.

- **Qwen** uses `qwen/env/bin/python` (CPython 3.12.7, NumPy 2.2.6, tokenizers 0.22.2) and the [prepared Qwen files](../README.md#repeat-the-six-stages-on-apple-silicon) in `qwen/{models,metal,vocabularies,patched}`. Exact replication checks ten binary digests from the [calibrated build](../../results/dspark/data/test/provenance.json). An independent rebuild can produce different hashes.
- **LFM** needs both LFM Q8_0 GGUF files, `adaptive.bin` and `llama.cpp.tar.gz` at the cache root. See the [asset manifest](../../artifacts/assets.json) and [LFM setup](../../docs/usage.md#lfm25-26b). This run uses the same Python environment, CMake and Apple compiler. The script builds one LFM runtime for all modes inside the snapshot.

## Run in local ORX

Create two separate root experiments in a local project with GitHub synchronization disabled. The table links to the public source for each run. The [measurement guide](../../paper/evidence/README.md#runs-and-input-selection) pairs these commits with the IDs recorded by ORX. Use `orx exp view set` with `--config` for the plan and `--file` for the [view](view.xml). For LFM, substitute Full for FR32 and `full_tps` for `fr32_tps` in the view.

| Model | Revision | ORX command | Plan |
|---|---|---|---|
| Qwen3-1.7B | [`9e9e8ee7`](https://github.com/sarrumkin/adaptive-d/commit/9e9e8ee7111c9edacc7d7b73754310f45dd16ec5) | `sh evaluation/humaneval/local.sh` | [qwen.json](qwen.json) |
| LFM2.5-2.6B | [`7481506e`](https://github.com/sarrumkin/adaptive-d/commit/7481506e6889cd2a7501b1a3fae9dfb0426b5ddc) | `sh evaluation/humaneval/lfm.sh` | [lfm.json](lfm.json) |

Run one experiment at a time on AC power. Use a checkout with both protocols and the current [sequence driver](sequence.py). Supply fresh experiment IDs for each repeat. Set `QWEN_RUN` to the run ID printed by the second command. A separate `--out` directory preserves the original measurements.

```sh
orx exp run "$QWEN_EXPERIMENT" --backend local --estimate
orx exp run "$QWEN_EXPERIMENT" --backend local
python3 -m evaluation.humaneval.sequence "$QWEN_EXPERIMENT" "$QWEN_RUN" "$LFM_EXPERIMENT" --out "build/humaneval-$QWEN_RUN"
```

The driver waits for Qwen, recomputes its scores and exports to `qwen/`. It then starts LFM if that experiment has no previous run, exporting to `lfm/`. A failed Qwen run stops the sequence. The default output is `results/humaneval/`. Only `--record-on orx/humaneval` requests Git commits for new files in that directory on the dedicated experiment branch.

## Additional checks

```sh
python3 -m evaluation.humaneval.audit results/humaneval/qwen
python3 -m evaluation.humaneval.audit results/humaneval/lfm
```

The [measurement audit](audit.py) checks settings and digests against calibration. It reconciles trace events with output IDs, vocabularies and server counters and compares passes by task and method. After a retry, it estimates sensitivity by removing each affected block from both passes. The primary analysis retains all scheduled blocks.

The field `agreement.cases` groups identical response variants within a task and pass. The pass index `rep` starts at zero and `first.position` starts at one. `round_vs_control_differences` lists direct differences between Adaptive-DSpark and the fixed calibration winner.

We added `heldout_all_agree` after the first LFM discrepancy. It removes an entire task if any method differs from AR in token IDs or stop reason on either pass. The recalculated interval is descriptive because selection depends on outputs. The original protocol keeps all responses and requires exact AR agreement for a positive conclusion.

The [LFM overlap audit](overlap.py) uses local ORX archives. It counts Python task IDs and related JavaScript tasks, then searches for complete Python prompts after whitespace normalization. [Saved results and source hashes](../../results/humaneval/lfm-overlap.json) cover 528 training records including explanation variants. Semantically equivalent prompts with different wording may remain. With those archives available, run `python3 -m evaluation.humaneval.overlap`.
