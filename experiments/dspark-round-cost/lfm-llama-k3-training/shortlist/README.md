# LFM DSpark physical shortlist for llama.cpp b11201

This is a CPU-prepared runtime variant. It does not change target AR or target
verification. A shortlist GGUF physically contains only the selected rows of
the shared target output head and DSpark Markov W2. The full Markov W1 remains
indexed by global token IDs. The graph sums reduced output and Markov logits,
maps each local argmax through `d2t` before consulting W1, then scatters the
final logits once into the full 128000-ID space for the existing sampler.

The same patched executable supports three paired conditions:

| Condition | Draft GGUF | Environment |
|---|---|---|
| Stock | Original full-vocabulary draft | `LLAMA_DSPARK_NATIVE_D2T=0` |
| Native reduced vocabulary | Shortlist draft | `LLAMA_DSPARK_NATIVE_D2T=1` |
| Reduced graph | Same shortlist draft | `LLAMA_DSPARK_NATIVE_D2T=0` |

The native mode retains b11201's two full-vocabulary scatters. Its `d2t`
assertion accepts I32, which `ggml_set_rows` supports. The reduced graph uses
I32 `d2t` for `ggml_get_rows` when mapping local argmax to a global ID. Both
reduced modes use identical GGUF rows and token IDs.

## Reproduce the CPU artifacts

```bash
bash experiments/dspark-round-cost/lfm-llama-k3-training/shortlist/build.sh
python3 experiments/dspark-round-cost/lfm-llama-k3-training/shortlist/shortlist.py train
python3 experiments/dspark-round-cost/lfm-llama-k3-training/shortlist/shortlist.py export \
  --ids tmp/lfm-shortlist-assets/teacher-train-ranked-ids.json \
  --draft ~/models/LFM2.5-2.6B/LFM2.5-2.6B-DSpark-Q8_0.gguf \
  --target ~/models/LFM2.5-2.6B/LFM2.5-2.6B-Q8_0.gguf \
  --sizes 8192 16384
```

`--ids` accepts a JSON array or `{ "ids": [...] }` in descending learned
priority. For ORX ranked inputs of exactly 8192 or 16384 IDs, run `export`
separately with `--sizes 8192` or `--sizes 16384`. The exporter reserves the
GGUF special IDs first, fills the remaining slots from the supplied ranking,
and writes `actual-ids-N.json` with the effective IDs and displaced IDs.
Use `--draft <tuned full-vocab GGUF>` to combine a learned W2/backbone with
the same physical shortlist; `--target` supplies its exact shared Q8_0 output
rows. Every output and W2 row is read back and checked byte for byte.

The built binaries are `tmp/lfm-shortlist-build/bin/llama-cli` and
`tmp/lfm-shortlist-build/bin/llama-server`. For a paired run, hold target,
command, workload and build fixed; change only the draft path and mode env.
This artifact has passed patch, compile, header, tokenizer, ID mapping and
tensor-row checks. [The CPU ggml graph smoke](ggml_smoke.cpp) also checks
local-to-global gather and final full-vocabulary scatter with real ggml ops.
On the eight selection articles, the 8192-row frequency model at K2 reproduced every
AR token and stop reason. Mean time to a finished summary was 4.331 s versus
4.658 s for stock K2. [Selection traces and model checksum](../data/3259886c-43c9-4c0a-8e5d-26dce8c3ae0d/native-selection.json).

## Reproduce the selected Gazeta checkpoint

The ORX selection used a frequency ranking trained on editorial summaries and
the 96 target-model replies. The command below uses that archived ranking and
writes a separate copy of the measured GGUF. Run it from the repository root.

```sh
study=experiments/dspark-round-cost/lfm-llama-k3-training
ranking="$study/data/eee55e9f-fab2-4c1a-9c9b-50eaba359a3d/freq-8192.json"
output=tmp/lfm-reproduced-freq-8192
python3 "$study/shortlist/shortlist.py" export --ids "$ranking" --sizes 8192 \
  --draft ~/models/LFM2.5-2.6B/LFM2.5-2.6B-DSpark-Q8_0.gguf \
  --target ~/models/LFM2.5-2.6B/LFM2.5-2.6B-Q8_0.gguf --output-dir "$output"
shasum -a 256 "$output/LFM2.5-2.6B-DSpark-shortlist-8192.gguf"
```

The measured GGUF has SHA-256 `e314b25df6c8830ae4a94086072531c27b0688a16736b3a67017fb1cb83b9aae`.
Its llama.cpp settings are `--spec-type draft-dspark --spec-draft-n-max 2 --spec-draft-p-min 0`
and `LLAMA_DSPARK_NATIVE_D2T=0`. [Verified export](../data/f4b7484b-6a2d-43ac-b25e-8fb5fb3d87a5/summary.json) · [Full server command](../transport.py).

## Size of the selected draft

The GGUF headers give the following Q8_0 tensor sizes. The output projection has
2048 columns per token and Markov W2 has 256. Each block of 32 weights occupies
34 bytes. [Tensor layout and row-copy checks](shortlist.py) · [Exact byte counts](manifest.json).

| Storage | Stock DSpark | Gazeta 8192 |
|---|---:|---:|
| Token rows scored by the draft | 128,000 | 8,192 |
| Output projection and Markov W2, MiB | 298.828 | 19.125 |
| Complete draft GGUF, MiB | 339.98 | 325.93 |

The two projections shrink by 93.6%. The stock draft borrows its output
projection from the target. The Gazeta draft carries its own 8192 output rows
and a 32 KiB local-to-global ID table. Its complete file shrinks by 4.1%.
The target retains its full vocabulary in both runs. On the eight selection
articles at K2, mean generation time fell from 3.589 to 3.233 s while the
accepted token count changed from 1111 to 1108. These clocks cover the full
generation phase. [Paired measurements](../data/df054f7f-71ad-4240-9b91-13b2051da408/summary.json).

[Build provenance](manifest.json) · [Graph patch](dflash-shortlist.patch) ·
[CPU exporter](shortlist.py)
