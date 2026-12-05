# Task-specific vocabulary pruning for DSpark

The method takes two training samples for a summarization task. Count LFM token IDs in the reference summaries and in greedy summaries produced by the fixed target on training documents. Exclude the terminal token from the teacher counts. Normalize the two histograms separately, mix them with weights 0.7 and 0.3, and sort in descending order with token ID as the tie-break. Reserve the termination IDs and tokenizer special IDs. Retain 8,192 global IDs. [Ranking](task_vocabulary.py)

The Q8_0 exporter gathers those rows from the target’s tied output embedding and the draft’s Markov W2. It copies the original quantized bytes and checks every exported row. The DSpark W1 remains indexed by the full vocabulary. An I32 lookup maps the reduced logits back to global IDs for verification by the original target. This implementation is for the pinned LFM2.5-2.6B and DSpark Q8_0 model pair. [DSpark architecture and pruned tensors](architecture.md) · [Exporter](shortlist.py) · [Pinned parent weights and tokenizer](assets.json) · [llama.cpp patch](dflash-shortlist.patch)

At fixed Q8 precision this reduces the output dimension of each scoring projection by 93.6% and the complete drafter file by 4.13%. The vocabulary fit uses zero optimizer steps. Starting from saved target outputs, the median verified build took 12.28 s for Gazeta and 7.34 s for WikiLingua on M1 Pro. On a new corpus, account separately for running the target on the training documents. [Native teacher times and six reproduced builds](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/preparation-cost/README.md)

## Fit a new corpus

Install NumPy and tokenizers (`python -m pip install numpy tokenizers==0.23.3`). Use UTF-8 JSONL files. Each reference row has a string field named `summary`. Each teacher row has integer `tokens` from the same LFM tokenizer and a `content_tokens` count excluding a terminal EOS. Use only training articles in both files. The destination contains the selected IDs, their map, the GGUF, and checksums for the source data and weights.

```sh
python scripts/prune_drafter.py \
  --references train-references.jsonl --teacher train-greedy.jsonl \
  --tokenizer tokenizer.json --draft LFM2.5-2.6B-DSpark-Q8_0.gguf \
  --target LFM2.5-2.6B-Q8_0.gguf --output-dir build/my-corpus
```

For the original Gazeta fit, the checksum-checked reconstruction additionally verifies that every ranked ID matches the historical run. The transfer pilot fits each new corpus with the same ranking and exporter. [Gazeta reconstruction](../scripts/fit_frequency.py) · [Transfer protocol](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/pilot/protocol.md)

## WikiLingua replication

For the full Russian WikiLingua replication, the ranking used 35,209 human training summaries and 96 greedy training outputs from the fixed LFM. Both ID-based control vocabularies and the learned vocabularies were evaluated under the same runtime. Use the fixed WikiLingua prompts and native measurements to reproduce the calibration choice and both held-out panels. The submission ZIP includes the following exact drafter files:

- `weights/WikiLingua-DSpark-freq-8192-Q8_0.gguf` (341,762,656 bytes), SHA-256 `749d816b43997be80f50eb473d25d31609ad8ef7c54435291a35453522753125`.
- `weights/WikiLingua-DSpark-combined-Q8_0.gguf` (341,762,656 bytes), SHA-256 `70833b7e0f2160456f7691ebe8fc91a0a35d745fc30fd0c78f3eb2bd5bf45fe6`.
- `weights/WikiLingua-DSpark-freq-8192-Q4_K_M.gguf` (200,286,816 bytes), SHA-256 `31506adbcaff96332a961fb1075931407463c067783655b8a62197e7f5900521`.

[Measurement protocol, input manifest and exact code revisions](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/wikilingua/protocol.md) · [Verification of the two test panels and weight precision](https://github.com/sarrumkin/universal-speculative-decoding/blob/9b7367f629a79e2e3b0311eeaf93e9a77abb2f3f/experiments/drafter-pruning/wikilingua/results.md)
