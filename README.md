# Adaptive D

**Adaptive Vocabulary Routing (AVR) for diffusion-based speculative decoding.** An answer can start in Russian, switch to Python, then return to prose. Before each draft block, a small router chooses which tokens the drafter should score. The target model always verifies with its full vocabulary.

[Paper](paper/main.pdf) · [LaTeX and data](paper/README.md) · [Results and measurements](results/README.md) · [Reproduce the study](evaluation/README.md) · [Quick start](#quick-start)

**Adaptive-DSpark** runs with Qwen3-1.7B and LFM2.5-2.6B. **Adaptive-DFlash2** runs with Qwen3-1.7B. The two Qwen drafters share the same five vocabularies and selection rule. Each has its own trained router and timing measurements.

## Qwen3-1.7B on Apple M1 Pro

On 108 prompts covering translation, passage QA, math and code, **Adaptive-DSpark reached 99.12 tokens/s and Adaptive-DFlash2 reached 94.64**. Both beat stock DSpark, DFlash2 and EAGLE-3 in all 12 blocks. On the full HumanEval benchmark, the two adaptive drafters ranked first and second among the methods tested.

| Method | 108 prompts, tokens/s | HumanEval (164), tokens/s |
|---|---:|---:|
| Adaptive-DSpark | **99.12** | **171.74** |
| Adaptive-DFlash2 | 94.64 | 169.79 |
| DFlash2 | 89.35 | 164.44 |
| DSpark | 79.05 | 131.60 |
| EAGLE-3 | 72.64 | 93.52 |
| n-gram | 97.88 | 126.12 |
| Autoregressive (AR) | 78.77 | 78.59 |

Each column comes from a [joint run](results/dflash2/README.md) with one request at a time. We divide total output tokens after the first token of each response by total decode time. All Qwen methods matched AR token IDs and stop reasons on both passes. HumanEval measures generation speed here. We did not execute the generated code. [HumanEval inputs and overlap checks](paper/evidence/README.md)

**What does the router add?** Against the fastest fixed vocabulary on calibration, AVR improved throughput by 5.64% for DSpark and 3.37% for DFlash2 on the main test set. Each comparison uses its own matched controls. The [original DSpark run](results/subset.md) measured 98.37 tokens/s for Adaptive-DSpark and 93.12 for FR32. On 12 additional prompts that mix prose and code, revisiting the decision every round improved throughput over choosing once by 17.77% for DSpark and 2.61% for DFlash2. [Follow one response](results/README.md#смена-словаря-внутри-ответа)

We selected the [108-prompt subset](results/subset.md) after the initial DSpark measurements, excluding 12 Spanish-to-German prompts because we had no German vocabulary. The [DFlash2 protocol](evaluation/adaptive-dflash2.md) specified this subset as a secondary analysis. On the original 120 prompts, AVR improved throughput over FR32 by 4.86% for [DSpark](results/measurements.md) and 2.64% for [DFlash2](results/dflash2/README.md).

## LFM2.5-2.6B on Apple M1 Pro

We found no public DFlash2 or EAGLE-3 weights for LFM at the time of the study. On a separate set of 108 prompts with the same task mix, Adaptive-DSpark reached **76.14 tokens/s**, up 42.82% over AR and 3.84% over the best fixed choice, the full vocabulary. On HumanEval it reached **96.42 tokens/s**, or 1.77 times AR throughput. Outputs differed from AR on one task in each set. [LFM measurements](results/humaneval/README.md) · [LFM setup](docs/usage.md#lfm25-26b)

To verify the four results tables offline, install NumPy and run `python3 paper/measure.py --check` from the repository root. [Data sources and matched runs](paper/README.md#verify-the-numbers)

## Quick start

Use an Apple Silicon Mac with Metal, Xcode Command Line Tools, CMake and Python 3.12. The examples below use Qwen3-1.7B. Each downloads the pinned llama.cpp sources and two Q8_0 models on demand. The trained routers and token lists ship with the project.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.2.6
```

### Adaptive-DSpark

```sh
sh src/Qwen3-1.7B/build.sh
python3 scripts/qwen.py prepare --download
python3 scripts/qwen.py run "Show the Python code for is_even(n) in a fenced block. In Russian, explain the result for 7 in one short sentence." --trace
```

The answer goes to stdout. The trace on stderr shows the anchor position, selected head and verification limit per round. For example, these four consecutive decisions came from the command above on the M1 Pro.

```text
adaptive pos=68 head=python L=4
adaptive pos=69 head=python L=4
adaptive pos=72 head=russian L=4
adaptive pos=73 head=russian L=4
```

Each head names a set of candidate tokens. A switch can happen even within a sentence. Use `--mode once` to keep the first decision or `--mode python` to force a particular head. The default is Round with four draft positions and up to four verifications (K4/L4). Set `--verification l2` for a fixed two-position limit. [Other modes, offline setup and tests](docs/usage.md)

### Adaptive-DFlash2

Use the same Python environment with the DFlash2 build and router. The two builds live in separate directories. DFlash2 uses K4/L4. Put `--drafter dflash2` before the subcommand.

```sh
sh src/Qwen3-1.7B/build.sh build/dflash2 dflash2
python3 scripts/qwen.py --drafter dflash2 prepare --download
python3 scripts/qwen.py --drafter dflash2 run "Show the Python code for is_even(n) in a fenced block. In Russian, explain the result for 7 in one short sentence." --trace
```

[Setup and verification](evaluation/dflash2/README.md) · [Training and calibration](docs/training.md) · [HumanEval protocol](evaluation/humaneval/README.md)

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

### One DFlash2 round

The router selects a vocabulary before the output projection. DFlash2 then keeps the 16 highest-scoring tokens **within that vocabulary** at each position. It maps these candidates back to their original token IDs before scoring adjacent pairs. Both selector tables stay intact, so the preceding token can fall outside the shortlist. [DFlash2 diagram](evaluation/dflash2/README.md) · [Selector implementation](src/Qwen3-1.7B/dflash2/qrouter-dflash2.h)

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

These releases trace the development of Adaptive-DSpark on LFM. Both Qwen drafters are available on `main`.

| Version | How the vocabulary is chosen | Status |
|---|---|---|
| [v1.0](versions/v1.0/README.md) | By output language, once per request | Historical |
| [v1.1](versions/v1.1/README.md) | By task and language | Historical |
| [v1.2](versions/v1.2/README.md) | By language, domain and output format | Historical |
| [v2.0](versions/v2.0/README.md) | A learned router chooses again each round | **Default** · verify up to four proposals (`l4`) or two (`l2`) |
| [v2.1](versions/v2.1/README.md) | Same router, plus adaptive verification | Separate LFM branch `release/v2.1` |

[Version history and original evidence](CHANGELOG.md)

## Repository structure

| Directory | Contents |
|---|---|
| [src/](src/) | Router implementation, vocabulary packers and llama.cpp patches |
| [artifacts/](artifacts/) | Trained router weights, token lists and lexical features |
| [training/](training/) | Retention loss, training labels, fitting and export |
| [evaluation/](evaluation/) | Datasets, experiment protocol, runners, scoring and paired statistics |
| [results/](results/) | Measurements, per-round decisions and figures |
| [scripts/](scripts/) | Commands to build, prepare and run each model |
| [tests/](tests/) | Offline checks and Metal regressions |
| [paper/](paper/) | Report, LaTeX source and Mermaid diagrams |

Each target has matching directories under `src/` and `artifacts/`. The setup scripts use the [download URLs and SHA-256 checksums](artifacts/assets.json) to fetch the base models into `build/`.

| Target | Source code | Router weights | Token lists |
|---|---|---|---|
| Qwen3-1.7B | [DSpark](src/Qwen3-1.7B/router/) · [DFlash2](src/Qwen3-1.7B/dflash2/) | [DSpark](artifacts/Qwen3-1.7B/router/) · [DFlash2](artifacts/Qwen3-1.7B/dflash2/) | [vocabularies/](artifacts/Qwen3-1.7B/vocabularies/) |
| LFM2.5-2.6B | [src/LFM2.5-2.6B/](src/LFM2.5-2.6B/) | [router/](artifacts/LFM2.5-2.6B/router/) | [vocabularies/](artifacts/LFM2.5-2.6B/vocabularies/) |

## Licensing

No license has been selected for the project's original code. See [model notices](artifacts/NOTICE.txt), the [Liquid AI license](artifacts/LFM2.5-2.6B/LICENSE-LiquidAI.txt) and the [llama.cpp license](src/LICENSE-llama.cpp.txt).
