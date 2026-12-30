# Draft vocabularies

| Vocabulary | LFM2.5-2.6B | Qwen3-1.7B |
|---|---:|---:|
| Full | 128,000 | 151,936 |
| FR32 | 32,768 | 32,768 |
| Russian | 8,192 | 8,192 |
| Python | 8,192 | 8,192 |
| Spanish | 8,192 | 8,192 |

Full scores every model row. FR32 contains frequent tokens across domains. The three specialist lists have equal width and different contents. Token IDs depend on the target. For example, `return` has ID 2954 in the LFM GGUF and 689 in Qwen.

On Qwen, the Russian and Python lists share only 948 of their 8,192 IDs. The Python list includes 3,731 IDs missing from FR32. Switching to Python can therefore restore useful candidates while reducing the number of rows scored. [Check these counts](../tests/test_qwen_data.py)

## What changes in each drafter

The output projection gives a base score for each candidate at each position. DSpark and DFlash2 share the four shortlists and full vocabulary on Qwen.

**DSpark** looks up the previous token in W1 and computes Markov corrections with W2. At the first position the previous token is the last confirmed token. Later positions use the preceding draft proposal. We gather the same rows of the output projection and W2 in the same order. W1 retains all rows. After adding the scores and taking the maximum, the drafter maps the local index to a global ID for the next position and for verification.

**DFlash2** prunes only the output projection. Its [pair selector](../src/Qwen3-1.7B/dflash2/qrouter-dflash2.h) takes the best 16 candidates at each position. Mapping local indices to global IDs before scoring pairs lets all vocabularies share both selector tables.

With the Python list, the drafter scores 8,192 candidates per position. If the desired token is missing, the target can supply it during verification. A miss at the first position loses the whole proposal. A miss at the fourth can still leave three accepted tokens.

## Adding a vocabulary

1. Tokenize a representative corpus with the target tokenizer and rank token IDs by frequency.
2. Save an ordered shortlist, gather the corresponding projection rows and update token membership features.
3. Extend the five-head policy and output dimensions, collect labels for the new head, then [retrain and calibrate the router](training.md). The target and drafter weights stay frozen.

## Files

- [Qwen vocabularies](../artifacts/Qwen3-1.7B/vocabularies/) include ID lists, compact features and checksums. The [packer](../src/Qwen3-1.7B/qwen_vocabulary.py) expands the features. The [runtime](../src/Qwen3-1.7B/router/qrouter.cpp) gathers Q8_0 rows at startup.
- [LFM vocabularies](../artifacts/LFM2.5-2.6B/vocabularies/) feed a [separate packer](../src/LFM2.5-2.6B/lfm_vocabulary.py). It writes selected rows without requantization, ID maps, features and router weights to a local bundle.
- [Data preparation](../evaluation/data/README.md) explains the source corpora and differences between the two recipes. Row order is part of the checksum.

[Architecture](architecture.md) · [Run a model](usage.md)
