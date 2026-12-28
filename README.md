# Adaptive DSpark

Adaptive DSpark chooses a draft vocabulary **on every decoding round**. A response can start in Russian, switch to Python and return to prose without reloading the drafter. The target model always verifies against its full vocabulary.

One DSpark backbone proposes four tokens. A small network estimates how many tokens each vocabulary will get right and accounts for the cost of using it. Only the selected output head runs. The five heads cover the full vocabulary (128,000 tokens), frequent tokens (32,768), Russian news, Python and Spanish (8,192 each).

## Quick start

For Apple Silicon with Metal, Xcode Command Line Tools, CMake and Python 3.11+. The scripts fetch pinned llama.cpp b11201 sources and two Liquid AI Q8_0 models (3.23 GB total). The trained router is included.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy
python3 scripts/build.py
python3 scripts/prepare.py --download
python3 scripts/run.py "Write a Python function and explain it in Russian." --trace
```

The answer goes to stdout. With `--trace`, stderr shows the selected vocabulary and verification length for each round. [Offline setup and checks](docs/usage.md)

## Versions

| Version | How the vocabulary is chosen | Status |
|---|---|---|
| [v1.0](versions/v1.0/README.md) | By output language, once per request | Historical |
| [v1.1](versions/v1.1/README.md) | By task and language | Historical |
| [v1.2](versions/v1.2/README.md) | By language, domain and output format | Historical |
| [v2.0](versions/v2.0/README.md) | A learned router chooses again each round | **Default** · verify up to four proposals (`l4`) or two (`l2`) |
| [v2.1](versions/v2.1/README.md) | Same router, plus adaptive verification | Experimental · verify one to four proposals (`dynamic`) |

This implementation targets LFM2.5-2.6B and DSpark Q8_0 with one active request and greedy sampling. Speed varies by task. Some outputs differed from greedy autoregressive decoding in the original experiments. [Version history and evidence](CHANGELOG.md)

## Repository structure

| Path | Contents |
|---|---|
| [src/](src/) | C++ router, verification policy, vocabulary packing and llama.cpp patch |
| [models/](models/) | Router weights, token lists and pinned assets |
| [scripts/](scripts/) | Build, prepare and run |
| [training/](training/) | Fit the router from labelled rounds with MLX |
| [tests/](tests/) | Correctness checks and a Metal regression test |
| [docs/](docs/) | [Architecture](docs/architecture.md) · [Vocabulary pruning](docs/pruning.md) · [Training](docs/training.md) · [Usage](docs/usage.md) |
| [versions/](versions/) | Design, findings and limits of each version |

## Licensing

No license has been selected for the project's original code. See [model notices](models/NOTICE.txt), the [Liquid AI license](models/LICENSE-LiquidAI.txt) and the [llama.cpp license](src/patches/LICENSE-llama.cpp.txt).
