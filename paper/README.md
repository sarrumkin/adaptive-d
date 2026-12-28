# Adaptive DSpark

[Open the paper](main.pdf) · [LaTeX source](main.tex) · [Study results](../results/README.md) · [Reproduction](../evaluation/README.md)

## Build the PDF

Use XeLaTeX, BibTeX, latexmk, PGFPlots, the CM Unicode fonts and Russian language support.
The checked-in vector diagrams let you build without Node.js. From this directory run

```sh
mkdir -p ../tmp/paper/build
latexmk -xelatex -halt-on-error -interaction=nonstopmode -outdir=../tmp/paper/build main.tex
cp ../tmp/paper/build/main.pdf main.pdf
```

Keep the PDF in this directory so its relative links resolve to the code, model manifest and data sources. For a standalone build, import the LaTeX source archive into Overleaf, select XeLaTeX and compile `main.tex`. The paper includes the measured values in [numbers.tex](numbers.tex). No model, Python environment or live benchmark is needed to compile it.

## Edit the figures

[projection.mmd](projection.mmd) and [choice.mmd](choice.mmd) are the Mermaid sources.
After editing, update the matching blocks in the [README](../README.md) and [architecture](../docs/architecture.md).
Rebuild the two diagrams with Mermaid CLI 12.2.0 and the shared [theme](mermaid.json).

```sh
mmdc -c mermaid.json -i projection.mmd -o projection.pdf
mmdc -c mermaid.json -i choice.mmd -o choice.pdf
```

## Verify the numbers

[measure.py](measure.py) reads the audited holdout summary and the saved calibration and training choices. It uses only Python's standard library. The fixed vocabulary is the same for every task. Ratios in [plot.tex](plot.tex) compare each method to AR on that task. Table 2 uses pooled TPS for both passes together.

From the repository root, run

```sh
python3 paper/measure.py
python3 paper/measure.py --check
```

The first command writes `paper/numbers.tex`. The second compares that file with a fresh calculation without writing anything. Rebuild the PDF, then run `python3 -m unittest discover -s tests -p test_paper.py -v`. With Poppler installed, the tests also compare printed rows and plot labels to `results/summary.json`.
