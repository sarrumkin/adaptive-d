# Adaptive D guides

[Project overview](../README.md) · [Paper](../paper/main.pdf) · [Results](../results/README.md)

A draft round starts with a prefix that the target model has already confirmed. The router picks one of five vocabularies, the drafter proposes a block, and the target verifies the proposals with its full vocabulary. The next round can use a different vocabulary.

| Goal | Guide |
|---|---|
| Run a local demo or inspect its trace | [Setup and commands](usage.md) |
| Follow a decision through DSpark or DFlash2 | [Architecture](architecture.md) and [runtime code](../src/README.md) |
| See which projection rows each method uses | [Vocabulary construction](pruning.md) |
| Understand the labels, loss and cost estimates | [Router training](training.md) |
| Check a concrete switch from prose to Python | [Example with five recorded decisions](../results/dspark/README.md#switching-vocabularies-within-a-response) |
| Recompute paper tables or repeat a benchmark | [Evaluation guide](../evaluation/README.md) |

## Names in the code and paper

A **head** scores the tokens in one draft vocabulary. **Full** uses every row in the experimental implementation. **FR32** uses 32,768 frequent tokens. **Russian**, **Python** and **Spanish** each use 8,192 tokens.

In the paper, **Pruned-Fixed** holds a shortlist constant, **Route once** chooses once per response, and **AVR** chooses before every block. In traces these modes appear as a vocabulary name, `once` and `round`. The [results index](../results/README.md#reading-the-run-files) explains which drafter each run used.
