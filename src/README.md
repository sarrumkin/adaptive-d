# Inference code

[Run a demo](../docs/usage.md) · [Follow one draft round](../docs/architecture.md) · [Training](../docs/training.md)

Start with the **target model**. Each directory contains the code that the build applies to a pinned llama.cpp revision. The corresponding [artifacts](../artifacts/) use the same target names. Downloaded models and generated builds stay under `build/`.

## Qwen3-1.7B

[The CLI](../scripts/qwen.py) chooses a drafter with `--drafter`. [The router registry](Qwen3-1.7B/qwen_routers.py) maps that choice to a build directory, weights and file signature. Both networks have the same shape. Their trained weights differ.

| Component | Entry point |
|---|---|
| Token features, network evaluation and vocabulary choice | [qrouter-policy.h](Qwen3-1.7B/router/qrouter-policy.h) |
| Shared round state, DSpark output rows and Markov correction | [qrouter.cpp](Qwen3-1.7B/router/qrouter.cpp) and [public interface](Qwen3-1.7B/router/qrouter.h) |
| DFlash2 top-16 candidates and pair selection | [qrouter-dflash2.h](Qwen3-1.7B/dflash2/qrouter-dflash2.h) |
| Vocabulary packing | [qwen_vocabulary.py](Qwen3-1.7B/qwen_vocabulary.py) |
| Build and integration | [build.sh](Qwen3-1.7B/build.sh), [common patch](Qwen3-1.7B/patches/llama.cpp.patch), [DFlash2 extension](Qwen3-1.7B/patches/dflash2.patch) |

## LFM2.5-2.6B

[The LFM build](../scripts/build.py) integrates DSpark with a [separate llama.cpp patch](LFM2.5-2.6B/patches/llama.cpp.patch). [The packer](LFM2.5-2.6B/lfm_vocabulary.py) prepares the projection rows and weights before inference. [live-k4.cpp](LFM2.5-2.6B/router/live-k4.cpp) selects the vocabulary for four draft positions. [verification.h](LFM2.5-2.6B/verification/verification.h) limits how many positions the target checks.

[Model notices](../artifacts/NOTICE.txt) · [llama.cpp license](LICENSE-llama.cpp.txt)
