# Adaptive Vocabulary Routing for Diffusion-Based Speculative Decoding

[Open the paper](main.pdf) · [LaTeX source](main.tex) · [Study results](../results/README.md) · [Data sources](evidence/README.md) · [Reproduction](../evaluation/README.md)

Adaptive Vocabulary Routing (AVR) is the common method behind Adaptive-DSpark and Adaptive-DFlash2. The report evaluates three target and drafter pairs. At the time of the experiments, we found no public DFlash2 or EAGLE-3 checkpoints for LFM2.5-2.6B.

| Report label | Vocabulary policy |
|---|---|
| Full | All draft tokens, using the experimental implementation |
| Pruned-Fixed | One fixed shortlist such as FR32 or Python 8K |
| Route once | The router picks a vocabulary in the first round and keeps it throughout the response |
| AVR | The router chooses again before every draft block |

The stock drafters use the original implementations. The calibration winner among all constant heads was Full for LFM and FR32 for both Qwen drafters. The [LFM calibration](https://github.com/sarrumkin/adaptive-dspark/blob/094dd4cdb9a619ee099334b82bcf549acd6580ad/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy/results.md#L244-L256) used both native and resident heads. The 108-prompt LFM test used native FR32. Table 4 reports stock DSpark and its FR32 variant. Section 6.2 isolates the router's effect with the full vocabulary in the same implementation, keeping the draft length fixed at four.

## Build the PDF

Use XeLaTeX, BibTeX, latexmk, TikZ, and the CM Unicode fonts.
The checked-in vector diagrams let you build without Node.js. Run these commands from the paper directory.

```sh
mkdir -p ../tmp/paper/build
latexmk -xelatex -halt-on-error -interaction=nonstopmode -outdir=../tmp/paper/build main.tex
cp ../tmp/paper/build/main.pdf main.pdf
```

The PDF links directly to the GitHub project and can be read outside the checkout. The paper includes the measured values in [numbers.tex](numbers.tex). No model, Python environment or live benchmark is needed to compile it.

For a standalone Overleaf project, run this command inside `paper/`, import the archive, choose XeLaTeX and compile `main.tex`.

```sh
mkdir -p ../build
zip ../build/AVR-LaTeX.zip *.tex lit.bib figures/*.pdf figures/*.mmd figures/*.tex figures/mermaid.json
```

## Edit the figures

All diagram sources, vector PDFs and the routing plot are in [figures/](figures/). The first two diagrams show a single draft round and its router. If [projection.mmd](figures/projection.mmd) or [choice.mmd](figures/choice.mmd) changes, update the matching blocks in the [README](../README.md) and [architecture](../docs/architecture.md). [training.mmd](figures/training.mmd) shows the Qwen training procedure. Rebuild them with Mermaid CLI 12.2.0 and the shared [theme](figures/mermaid.json).

```sh
cd figures
mmdc -c mermaid.json -i projection.mmd -o projection.pdf
mmdc -c mermaid.json -i choice.mmd -o choice.pdf
mmdc -c mermaid.json -i training.mmd -o training.pdf
```

[switching.tex](figures/switching.tex) plots the 196 decisions for the first pass of `mixed-ru/count_restarts`. The two code fences split the output into three segments. The first proposed token assigns a round to a segment. The routing example in Section 3.5 recovers the predicted lengths from the recorded utilities in round 65 and the saved Qwen prices and lambda.

## Verify the numbers

[avr.py](avr.py) calculates the four results tables. Each row pools both passes for one method. Speedup divides unrounded tokens per second by the AR speed in that same run. On both Qwen workloads, DSpark + FR32 was timed in a separate run with its own AR and Adaptive-DSpark controls. The matched AR and Adaptive-DSpark speeds were 77.83 and 98.37 TPS on the main workload, and 72.85 and 159.05 TPS on HumanEval. The highest TPS in the joint run appears in bold.

- Table 3 uses the [joint Qwen measurement](../results/dflash2/data/test/responses.jsonl.gz) of both adaptive and stock drafters. The [earlier DSpark run](../results/dspark/data/test/responses.jsonl.gz) provides the DSpark + FR32 row and the paired DSpark controls for the main workload. The joint run supplies the DFlash2 controls. Deltas are paired within each run.
- Table 4 uses the [original LFM measurement](evidence/lfm-main.jsonl.gz). The main comparison for each target retains nine prompts per block across 12 blocks. Spanish to German was excluded after the original DSpark measurements because the set of specialized vocabularies lacked German. Training and calibration were unchanged. The DFlash2 protocol preselected this 108-prompt subset as a secondary analysis. Its primary 120-prompt comparison against FR32 gained 2.64%, below the 3% point-estimate target.
- Tables 5 and 6 use all 164 HumanEval tasks in the [joint Qwen run](../results/dflash2/data/humaneval/responses.jsonl.gz) and [LFM run](../results/humaneval/lfm/responses.jsonl.gz). Table 5 takes DSpark + FR32 and its matching AR reference from the [earlier Qwen run](../results/humaneval/qwen/responses.jsonl.gz). The 12 Python tasks in each main test also occur in HumanEval. The [data notes](evidence/README.md) report results after training and calibration tasks are removed. Only generation speed and agreement with AR were measured.

[panels.py](panels.py) reads [Qwen responses](../results/dspark/data/test/responses.jsonl.gz) and [LFM responses](evidence/lfm-main.jsonl.gz). The latter is a compact extract of the [archived LFM experiment](https://github.com/sarrumkin/adaptive-dspark/tree/094dd4cdb9a619ee099334b82bcf549acd6580ad/experiments/adaptive-dspark/benchmarks/block-head-routing/live-policy). It includes all 1,200 records with task and pass identifiers, output IDs, stop reasons and timings. To reproduce the extract in a clone with the research archive, run `python3 -m paper.panels` from the repository root. The exporter pins commit `094dd4cdb9a619ee099334b82bcf549acd6580ad` and checks the SHA-256 digest of the evidence archive.

For each method, sum all output IDs after the first ID in each response, including subsequent EOS, and divide by total server decode seconds. Keep divergences from AR. Both 108-prompt comparisons use [paired block bootstrap](../evaluation/comparisons.py) with 50,000 resamples and seed 20261228. The [original LFM comparison](../versions/v2.0/README.md) used 10,000 resamples and seed 20261223. In the last block of the second LFM pass, the machine switched to battery power for Full, FR32 and stock DSpark. The comparison retains that block and both divergent generations of MultiPL-E-js/83. The [Qwen protocol](../evaluation/protocols/dspark.md) and its [full results](../results/dspark/measurements.md) still describe the original 120 prompts.

For each neural drafter, pool the counters over both passes before dividing. Let R, D and A be the sums of `draft_rounds`, `draft_n` and `draft_n_accepted`. The LFM export renames `draft_cycles` to `draft_rounds`. Acceptance rate is A/D. Mean acceptance length τ = 1 + A/R includes one target token per verification round, following [DSpark](https://arxiv.org/html/2607.05147v1#S4.SS1). Mean round time is the sum of `predicted_ms` divided by R. Percent changes use unrounded values.

The first Qwen run recorded 8,644 accepted proposals over 8,430 rounds for Adaptive-DSpark. These counters belong to the DSpark vocabulary controls. Table 3 uses the new measurement of Adaptive-DSpark taken alongside Adaptive-DFlash2.

EOS can end the last round before the extra target token. A length limit can leave a final single-token step without drafting. Compute TPS from the actual output counts above. AR has no draft and n-gram skips drafting on misses, so the tables omit their draft statistics.

For the literature comparison in Section 2.3, use Tables 1 and 2 of [DynaSpec](https://arxiv.org/pdf/2510.13847v3). Divide each published mean throughput by the full-vocabulary EAGLE-2 mean, subtract one and multiply by 100. The seven-task means are 81.47, 89.83 and 94.98 tokens/s, and the HumanEval rates are 81.59, 81.60 and 95.01. These measurements belong to the cited study.

From the repository root in the project Python environment with NumPy, run

```sh
python3 paper/measure.py
python3 paper/measure.py --check
```

The first command writes [numbers.tex](numbers.tex). The second compares that file with a fresh calculation without writing anything. Rebuild the PDF, then run `python3 -m unittest discover -s tests -p test_avr.py -v` and `python3 -m unittest discover -s tests -p test_paper.py -v`. With Poppler installed, tests check the printed tables against the recomputed subsets and verify the routing example.
