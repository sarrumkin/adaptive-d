# Routers and vocabulary files

[Setup](../docs/usage.md) · [How to build a vocabulary](../docs/pruning.md) · [Model sources and checksums](assets.json) · [Notices](NOTICE.txt)

Choose a target model first. The two Qwen drafters share token lists. Each target and drafter pair needs its own router weights and measured costs.

| Target | Drafter | Trained weights | Policy and calibration | Token lists |
|---|---|---|---|---|
| Qwen3-1.7B | DSpark | [router.bin](Qwen3-1.7B/router/router.bin) | [model.json](Qwen3-1.7B/router/model.json) | [Qwen](Qwen3-1.7B/vocabularies/) |
| Qwen3-1.7B | DFlash2 | [router.bin](Qwen3-1.7B/dflash2/router.bin) | [model.json](Qwen3-1.7B/dflash2/model.json) | [Qwen](Qwen3-1.7B/vocabularies/) |
| LFM2.5-2.6B | DSpark | [weights.npz](LFM2.5-2.6B/router/weights.npz) | [model.json](LFM2.5-2.6B/router/model.json) | [LFM](LFM2.5-2.6B/vocabularies/) |

Each `.i32` file is an ordered list of global token IDs for one pruned vocabulary. The full vocabulary uses the model’s original rows. The compact `lexicon.npz` stores token features for routing. The two Qwen weight files have different [format identifiers](../src/Qwen3-1.7B/qwen_routers.py) to prevent loading one drafter’s router into the other.

The base models and llama.cpp sources are downloaded into `build/` by the setup commands. Qwen gathers the selected rows at server startup. LFM packs the rows and policy into a local `adaptive.bin` before startup. Checking the [paper measurements](../README.md#verify-the-paper) requires neither download.
