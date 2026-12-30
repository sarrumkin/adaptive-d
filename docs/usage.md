# Running Adaptive D

[Qwen3-1.7B](#qwen3-17b) · [LFM2.5-2.6B](#lfm25-26b) · [Offline setup](#offline-setup) · [Tests](#tests)

For a CPU-only check of the paper, follow the [verification instructions](../README.md#verify-the-paper). To generate text, use an Apple Silicon Mac with Metal, Xcode Command Line Tools, CMake, Git, curl and Python 3.12. Run all commands from the repository root. Both demos use the same Python environment.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.2.6
```

## Qwen3-1.7B

Install either drafter or both. Each uses its own build and router weights. Put `--drafter` and `--work` before `prepare` or `run`. After the first setup, repeat only the `run` command.

### Adaptive-DSpark

```sh
sh src/Qwen3-1.7B/build.sh
python3 scripts/qwen.py prepare --download
python3 scripts/qwen.py run "Show the Python code for is_even(n) in a fenced block. In Russian, explain the result for 7 in one short sentence." --trace
```

The build uses a [pinned llama.cpp revision](../artifacts/assets.json) and a [local patch](../src/Qwen3-1.7B/patches/llama.cpp.patch). The server, models and expanded tables live in `build/qwen/`. The server loads both Q8_0 models in one process and gathers projection rows at startup. [Router weights, token lists and lexical features](../artifacts/Qwen3-1.7B/) ship with the project.

### Adaptive-DFlash2

```sh
sh src/Qwen3-1.7B/build.sh build/dflash2 dflash2
python3 scripts/qwen.py --drafter dflash2 prepare --download
python3 scripts/qwen.py --drafter dflash2 run "Show the Python code for is_even(n) in a fenced block. In Russian, explain the result for 7 in one short sentence." --trace
```

This build lives in `build/dflash2/`. The two Qwen drafters share vocabulary lists. DFlash2 uses a [different selector](../evaluation/dflash2/README.md#one-dflash2-round) and its own calibrated router.

### Qwen vocabulary modes

| `--mode` | Choice |
|---|---|
| `round` | Choose from all five vocabularies before each draft block. This is the default. |
| `once` | Use the router’s first decision for the entire response. |
| `general` | Choose between Full and FR32 each round. |
| `specialists` | Choose among Russian, Python and Spanish each round. |
| `full`, `fr32`, `russian`, `python`, `spanish` | Force one vocabulary for the whole response. |

## LFM2.5-2.6B

```sh
python3 scripts/build.py
python3 scripts/prepare.py --download
python3 scripts/run.py "Write a Python sorting function and explain how it works." --trace
```

Adaptive-DSpark on LFM uses a [patch for llama.cpp b11201](../src/LFM2.5-2.6B/patches/llama.cpp.patch) and [LFM-specific weights and token lists](../artifacts/LFM2.5-2.6B/). The router chooses a vocabulary every round.

## Reading a trace

Each invocation starts a single-slot server, generates greedily and stops the server. The answer goes to stdout. With `--trace`, stderr shows the anchor position, selected vocabulary and verification limit. For example, `adaptive pos=45 head=python L=4` means the router chose Python at position 45. The target can check up to four proposals. It can accept fewer.

| Option | Effect |
|---|---|
| `--verification l4` | Check up to four draft tokens. This is the default. |
| `--verification l2` | DSpark only. Check up to two tokens from the same four-position draft. |
| `--max-tokens 256` | Limit the response to 256 tokens. The formatted prompt and response share 2,048 positions for Qwen or 4,096 for LFM. |
| `--trace` | Print the decisions after generation. |

## Offline setup

Use the filenames and SHA-256 digests in [the asset manifest](../artifacts/assets.json). For Qwen, put `llama.tar.gz` in the build directory and both GGUF files in its `models/` subdirectory. Run the same build and prepare commands above without `--download`.

| Build directory | Target | Drafter |
|---|---|---|
| `build/qwen/` | `Qwen3-1.7B-Q8_0.gguf` | `Qwen3-1.7B-DSpark-Q8_0.gguf` |
| `build/dflash2/` | `Qwen3-1.7B-Q8_0.gguf` | `qwen3-17b-dflash2-Q8_0.gguf` |

For a custom DSpark directory, pair `sh src/Qwen3-1.7B/build.sh build/local` with `python3 scripts/qwen.py --work build/local prepare`. Use the same `--work` setting for inference.

For LFM, preserve the original GGUF filenames and keep the external directory available after preparation.

```sh
python3 scripts/build.py --archive /path/to/llama-source-b11201.tar.gz
python3 scripts/prepare.py --models /path/to/gguf
```

## Tests

```sh
python3 -m unittest discover -s tests -v
```

Tests with missing optional dependencies, models or input files report skips. Each target and drafter pair has a Metal test. Prepare all three demos to exercise them. The full suite also uses [evaluation dependencies](../evaluation/requirements.txt) and [source data](../evaluation/data/README.md). See the [evaluation guide](../evaluation/README.md) for installing external baselines and retraining the router.
