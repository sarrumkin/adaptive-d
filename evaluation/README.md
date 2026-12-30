# Reproducing the experiments

[Results by paper table](../results/README.md) · [Study protocols](protocols/README.md) · [Datasets and vocabularies](data/README.md) · [Run a demo](../docs/usage.md)

## Check existing measurements

Start with the [CPU-only setup](../README.md#verify-the-paper). These commands run from the project root using Python 3.12 and NumPy. They need no network, model weights, GPU or ORX installation.

| Goal | Command |
|---|---|
| Verify the paper’s numerical inputs for both targets | `python3 paper/measure.py --check` |
| Replay the [joint Qwen study](../results/dflash2/README.md), including Mixed and HumanEval | `python3 -m evaluation.dflash2.replay` |
| Compare the regenerated [joint tables](../results/dflash2/measurements.md) with the release | `python3 -m evaluation.dflash2.report --check` |
| Inspect the [original Qwen DSpark controls](../results/dspark/subset.md) on 108 prompts | `python3 -m evaluation.subset` |
| Recompute the original 120-prompt DSpark test and Mixed results | `python3 -m evaluation.analyze --timing-only` |
| Verify [the separate DSpark study on HumanEval](../results/humaneval/README.md) for Qwen | `python3 -m evaluation.humaneval.results results/humaneval/qwen` |
| Verify the same study on LFM | `python3 -m evaluation.humaneval.results results/humaneval/lfm` |

The [joint run](dflash2/README.md) calls Adaptive-DFlash2 `round` and Adaptive-DSpark `dspark_round`. The original DSpark and [separate HumanEval runs](humaneval/README.md) call Adaptive-DSpark `round`. Compare methods within one run.

## Choose a study to repeat

- **DSpark on Qwen** uses the six stages below. The shared modules here implement the original [study](study.py), [engine](engine.py), [trace checks](traces.py) and [paired statistics](comparisons.py).
- **DFlash2 and DSpark on Qwen** share the same inputs and vocabulary files. See [dflash2/](dflash2/README.md) for the new router and joint measurements.
- **DSpark on the complete HumanEval benchmark** uses separate Qwen and LFM runs. See [humaneval/](humaneval/README.md) for model-specific task histories and checks.
- **The main LFM workload** comes from an earlier study. [The compact evidence and extraction instructions](../paper/evidence/README.md) cover the records needed to check the paper. The historical training states are outside this release.

## Original DSpark study on Qwen

The [protocol](protocols/dspark.md) defines the controls and success criterion. The [data guide](data/README.md) describes the sources, split and vocabulary construction.

The [subset calculator](subset.py) checks the full test, then removes one Spanish-to-German translation per block for every method and both passes. This retrospective selection leaves 108 prompts. The command prints Markdown and leaves the original files unchanged.

[Timing analysis](analyze.py) checks the [prompt index](../results/dspark/data/panel.tsv), server records, engine versions, training and calibration dependencies, token IDs and decisions. The `--timing-only` command writes `build/analysis/timing.json` with throughput, latency, paired intervals, AR differences and vocabulary frequencies. [Block resampling](comparisons.py) keeps both passes together. The n-gram counter skips steps with no match, so we omit its acceptance length.

### Rescore outputs

Use Python’s `ast.parse` for Python and Node.js on the executable search path for JavaScript (`node --check`, version 26.5.0 in the study).

```sh
python3 -m pip install -r evaluation/scoring-requirements.txt
python3 evaluation/data/prepare.py --download
python3 -m evaluation.analyze
python3 -m evaluation.publish
```

Preparation downloads the datasets and tokenizer, then verifies the input and reference hashes. No models run. `build/analysis/summary.json` includes [first-pass scores](quality.py) and vocabulary choices by response region. The `test/` and `mixed/` subdirectories contain per-response `quality.jsonl.gz` files. In `mixed/rounds.json`, the first token after the anchor determines the region. Code fences delimit the Python block. Ambiguous regions are `unclassified`.

The Mixed format check requires text on either side of one Python block and a parseable function with the requested name. A single pair of code fences suffices for region labels even when the response fails the format check. We did not grade the explanation or execute any generated code.

The [publisher](publish.py) writes `measurements.md` and `task-speed.svg` next to the summary. See the [paper guide](../paper/README.md) to regenerate the TeX numbers and build the PDF.

### Repeat the six stages on Apple Silicon

Use a plugged-in Apple Silicon Mac with Metal, the development tools listed in [setup](../docs/usage.md), Node.js and Python 3.12. Run one measurement at a time with the machine otherwise idle. Loading, warm-up and prompt processing are timed separately. The converter for EAGLE-3 uses its own environment and the packer verifies the converted file.

```sh
python3 -m venv build/qwen/env
source build/qwen/env/bin/activate
python3 -m pip install -r evaluation/requirements.txt
sh src/Qwen3-1.7B/build.sh
python3 -m venv build/qwen-convert
build/qwen-convert/bin/python -m pip install -r evaluation/conversion-requirements.txt
python3 scripts/qwen.py prepare --download --baselines --converter-python build/qwen-convert/bin/python
python3 evaluation/data/prepare.py --download
```

These steps also prepare the Qwen cache for the follow-up studies. When using a separate ORX checkout, set `ADAPTIVE_CACHE` in its launch environment to the **absolute** path of this checkout’s `build/` directory. The [launch scripts](cache.sh) otherwise look in the current checkout’s `build/`.

```sh
python3 -m evaluation.reproduce repeat-01 --through train
```

| Stage | What to check |
|---|---|
| `verify` | Stock DSpark K4, Full and four pruned heads, CPU checks, token features and n-gram on five development prompts |
| `teacher` | Labels for all five heads on shared prefixes from 240 training and 60 calibration prompts |
| `calibrate` | 31 configurations on 60 prompts, the best fixed and fixed 8K vocabularies, drafter settings and costs |
| `train` | Fit and epoch selection, Python/C++ agreement and five modes on calibration inputs |
| `test` | 14 modes on 120 new prompts, with a different order on each of two passes |
| `mixed` | Two passes on 12 longer prompts combining explanations and code |

Inspect `build/qwen/replications/repeat-01/data/train/`. The file `model.json` records costs, λ, the selected epoch and the weight digest. Check `validation.json` for decision agreement and `summary.json` for calibration speed. Resume to reuse completed stages with unchanged settings.

```sh
python3 -m evaluation.reproduce repeat-01 --resume
```

The [local runner](reproduce.py) shares the [measurement code](study.py) with ORX. A repeat produces its own costs and weights. Raw files stay in `build/qwen/runs/`. Each replication directory contains configurations, `runs.json`, portable `data/` and final `analysis/`. The demo weights and released results remain intact. To analyze the new records, pass `--data build/qwen/replications/repeat-01/data` to `evaluation.analyze`.

### Original run identifiers

The [release manifest](../results/dspark/runs.json) lists ORX IDs and source revisions for each stage. If the optional `research/qwen-retention` branch is present, inspect its original experiment index with `git show research/qwen-retention:experiments/qwen3-retention/results.md`.
