# Adaptive-DSpark

[Open the paper](main.pdf) · [LaTeX source](main.tex) · [Study results](../results/README.md) · [Reproduction](../evaluation/README.md)

## Build the PDF

Use XeLaTeX, BibTeX, latexmk, PGFPlots, the CM Unicode fonts and Russian language support.
The checked-in vector diagrams let you build without Node.js. From this directory run

```sh
mkdir -p ../tmp/paper/build
latexmk -xelatex -halt-on-error -interaction=nonstopmode -outdir=../tmp/paper/build main.tex
cp ../tmp/paper/build/main.pdf main.pdf
```

The PDF links directly to the GitHub project and can be read outside the checkout. The paper includes the measured values in [numbers.tex](numbers.tex). No model, Python environment or live benchmark is needed to compile it.

For a standalone Overleaf project, run this command inside `paper/`, import the archive, choose XeLaTeX and compile `main.tex`.

```sh
zip ../Adaptive-DSpark-LaTeX.zip *.tex lit.bib projection.pdf choice.pdf training.pdf *.mmd mermaid.json
```

## Edit the figures

The first two diagrams show a single draft round and its router. If [projection.mmd](projection.mmd) or [choice.mmd](choice.mmd) changes, update the matching blocks in the [README](../README.md) and [architecture](../docs/architecture.md). [training.mmd](training.mmd) shows the Qwen training procedure. Rebuild them with Mermaid CLI 12.2.0 and the shared [theme](mermaid.json).

```sh
mmdc -c mermaid.json -i projection.mmd -o projection.pdf
mmdc -c mermaid.json -i choice.mmd -o choice.pdf
mmdc -c mermaid.json -i training.mmd -o training.pdf
```

[plot.tex](plot.tex) compares LFM Full and Round to AR within each task. Code pools HumanEval and MultiPL-E before computing TPS. [switching.tex](switching.tex) plots the 196 decisions for the first pass of `mixed-ru/count_restarts`. The two code fences split the output into three segments. The first proposed token assigns a round to a segment. The routing example in Section 3.4 recovers the predicted lengths from the recorded utilities in round 65 and the saved Qwen prices and lambda.

## Verify the numbers

The two original experiments each have 120 prompts, grouped into 12 blocks of 10 and run twice. The article separates Spanish to German after observing the results. Each pass retains the same nine prompts per block across all methods. Neither training nor calibration changes. Section 6 reports the LFM task breakdown and discusses the omitted direction separately. The Qwen benchmark rows use the same test responses, including 12 Python tasks from HumanEval. These are exploratory slices of the 108 prompts, with no additional benchmarks run for the paper. The separately collected Mixed set is unchanged.

[panels.py](panels.py) reads [Qwen responses](../results/data/test/responses.jsonl.gz) and [LFM responses](lfm.jsonl.gz). The latter is a compact extract of the [archived LFM experiment](https://github.com/sarrumkin/adaptive-dspark/tree/094dd4cdb9a619ee099334b82bcf549acd6580ad/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy). It includes all 1,200 records with task and pass identifiers, output IDs, stop reasons and timings. To reproduce the extract in a clone with the research archive, run `python3 -m paper.panels` from the repository root. The exporter pins commit `094dd4cdb9a619ee099334b82bcf549acd6580ad` and checks the SHA-256 digest of the evidence archive.

For each method, sum all output IDs after the first ID in each response, including subsequent EOS, and divide by total server decode seconds. Keep divergences from AR. Both 108-prompt comparisons use [paired block bootstrap](../evaluation/comparisons.py) with 50,000 resamples and seed 20261228. The [original LFM comparison](../versions/v2.0/README.md) used 10,000 resamples and seed 20261223. In the last block of the second LFM pass, the machine switched to battery power for Full, FR32 and stock DSpark. The comparison retains that block and both divergent generations of MultiPL-E-js/83. The [Qwen protocol](../evaluation/protocol.md) and its [full results](../results/README.md) still describe the original 120 prompts.

For each neural drafter, pool the counters over both passes before dividing. Let R, D and A be the sums of `draft_rounds`, `draft_n` and `draft_n_accepted`. The LFM export renames `draft_cycles` to `draft_rounds`. Acceptance rate is A/D. Mean acceptance length τ = 1 + A/R includes one target token per verification round, following [DSpark](https://arxiv.org/html/2607.05147v1#S4.SS1). Mean round time is the sum of `predicted_ms` divided by R. Percent changes use unrounded values.

| Adaptive-DSpark | Rounds (R) | Proposed (D) | Accepted (A) | Acceptance rate | τ | Round, ms |
|---|---:|---:|---:|---:|---:|---:|
| LFM2.5-2.6B | 10,636 | 42,514 | 21,754 | 51.17% | 3.05 | 39.96 |
| Qwen3-1.7B | 8,430 | 33,594 | 8,644 | 25.73% | 2.03 | 20.60 |

EOS can end the last round before the extra target token. A length limit can leave a final single-token step without drafting. Compute TPS from the actual output counts above. AR has no draft and n-gram skips drafting on misses, so the tables omit their draft statistics.

For the literature comparison in Table 1, use Tables 1 and 2 of [DynaSpec](https://arxiv.org/pdf/2510.13847v3). Divide each published mean throughput by the full-vocabulary EAGLE-2 mean, subtract one and multiply by 100. The seven-task means are 81.47, 89.83 and 94.98 tokens/s, and the HumanEval rates are 81.59, 81.60 and 95.01. These measurements belong to the cited study.

From the repository root in the project Python environment with NumPy, run

```sh
python3 paper/measure.py
python3 paper/measure.py --check
```

The first command writes [numbers.tex](numbers.tex). The second compares that file with a fresh calculation without writing anything. Rebuild the PDF, then run `python3 -m unittest discover -s tests -p test_paper.py -v`. With Poppler installed, tests compare the printed rows for both models and the task plot labels to the recomputed subsets.
