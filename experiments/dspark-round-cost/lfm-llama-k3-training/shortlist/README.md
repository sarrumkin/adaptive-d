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
Runtime acceptance and speed need the scheduled model run.

[Build provenance](manifest.json) · [Graph patch](dflash-shortlist.patch) ·
[CPU exporter](shortlist.py)
