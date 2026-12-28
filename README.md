# Adaptive DSpark

**Choose a draft vocabulary on every decoding round.** An answer can start in Russian, switch to Python, then return to prose. A small router uses the current prefix and hidden states to select one of five vocabulary heads. All heads share a DSpark backbone and its KV cache. The target model always verifies with its full vocabulary.

Paper · [Results and measurements](results/README.md) · [Reproduce the study](evaluation/README.md) · [LFM setup](docs/usage.md#lfm25-26b)

## Quick start

The main example uses Qwen3-1.7B and its DSpark drafter, both Q8_0. Use an Apple Silicon Mac with Metal, Xcode Command Line Tools, CMake and Python 3.12. The two GGUFs and the pinned llama.cpp sources are downloaded on demand. The small router and candidate lists ship with this project.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.2.6
sh src/qwen/build.sh
python3 scripts/qwen.py prepare --download
python3 scripts/qwen.py run "Write a Python function and explain it in Russian." --trace
```

The answer goes to stdout. The trace on stderr shows the anchor position, selected head and verification limit per round. Use `--mode once` to keep the first decision or `--mode python` to force a particular head. The default is Round with four draft positions and up to four verifications (K4/L4). Set `--verification l2` for a fixed two-position limit. [Other modes, offline setup and tests](docs/usage.md)

## What changes during decoding

| Draft vocabulary | Qwen3-1.7B | LFM2.5-2.6B |
|---|---:|---:|
| Full | 151,936 | 128,000 |
| FR32 | 32,768 | 32,768 |
| Russian | 8,192 | 8,192 |
| Python | 8,192 | 8,192 |
| Spanish | 8,192 | 8,192 |

Russian, Python and Spanish have the same width and different token IDs. Switching between them changes which tokens can be proposed at a given cost. Only the chosen head runs during generation. The router sees no task label.

### One DSpark round

The vocabulary determines the rows used by both projections and the map back to global token IDs. The diagram shows one draft position. Each subsequent Markov correction uses the preceding proposal.

```mermaid
flowchart TD
    P["Prefix"] --> D["Draft Backbone"]
    D --> H["Hidden States"]
    P --> R["Router"]
    H --> R
    R --> V["Selected Vocabulary"]

    T["Previous Token"] --> E["Token Embedding"]
    E --> M["Markov Projection"]
    H --> O["Output Projection"]

    V -.-> M
    V -.-> O
    V -.-> I["Token ID Map"]

    M -->|Correction| S(("+"))
    O -->|Base Scores| S
    S --> L["Logits"]
    L --> A["Argmax"]
    A --> ID["ID Lookup"]
    I -.-> ID
    ID --> B["Draft Block"]
    B --> F["Target Verification"]

    classDef router fill:#e8eeff,stroke:#5274d9,color:#19356f
    classDef modified fill:#e4f5eb,stroke:#309564,color:#164d32
    class R,V router
    class M,O,I,ID modified
```

### The router

The network predicts how many consecutive proposals each head is likely to retain. The expected progress is one target token plus that length. The router subtracts the calibrated cost penalty and picks the largest utility. The three 8K heads share a cost.

```mermaid
flowchart TD
    A["Prefix"] --> F["Token Features"]
    B["Draft States"] --> N["Router MLP"]
    T["Target State"] --> N
    F --> N

    N --> V1["l₁"]
    N --> V2["l₂"]
    N --> V3["l₃"]
    N --> V4["l₄"]
    N --> V5["l₅"]

    V1 --> U["Expected Utility"]
    V2 --> U
    V3 --> U
    V4 --> U
    V5 --> U
    C["Calibrated Costs"] --> U
    U --> D["Argmax"]
    D --> V["Selected Vocabulary"]

    classDef network fill:#e8eeff,stroke:#5274d9,color:#19356f
    classDef output fill:#e4f5eb,stroke:#309564,color:#164d32
    classDef candidate fill:#f1f3f5,stroke:#9ca3af,color:#374151
    class N,U network
    class V output
    class V1,V2,V3,V4,V5 candidate
```

[Architecture](docs/architecture.md) · [Token lists](docs/pruning.md) · [Training and calibration](docs/training.md)

## Versions

| Version | How the vocabulary is chosen | Status |
|---|---|---|
| [v1.0](versions/v1.0/README.md) | By output language, once per request | Historical |
| [v1.1](versions/v1.1/README.md) | By task and language | Historical |
| [v1.2](versions/v1.2/README.md) | By language, domain and output format | Historical |
| [v2.0](versions/v2.0/README.md) | A learned router chooses again each round | **Default** · verify up to four proposals (`l4`) or two (`l2`) |
| [v2.1](versions/v2.1/README.md) | Same router, plus adaptive verification | Separate LFM branch `release/v2.1` |

[Version history and original evidence](CHANGELOG.md)

## Repository structure

| Path | Contents |
|---|---|
| [src/qwen/](src/qwen/) | Qwen policy, resident projections, pinned patch and Metal build |
| [src/router/](src/router/), [src/verification/](src/verification/), [src/patches/](src/patches/) | LFM policy, fixed verification limits and pinned llama.cpp patch |
| [src/vocabulary/](src/vocabulary/) | Model-specific vocabulary packers |
| [models/](models/) | Router weights, token lists and pinned asset hashes |
| [scripts/](scripts/) | Build, prepare and run each model |
| [training/](training/) | Shared retention loss, Qwen labels, fitting and export |
| [evaluation/](evaluation/) | Data, experiment protocol, runners, scoring and paired statistics |
| [results/](results/), [paper/](paper/) | Measured results, portable records, figures, report and source |
| [tests/](tests/) | Offline checks and Metal regressions |

## Licensing

No license has been selected for the project's original code. See [model notices](models/NOTICE.txt), the [Liquid AI license](models/LICENSE-LiquidAI.txt) and the [llama.cpp license](src/patches/LICENSE-llama.cpp.txt).
