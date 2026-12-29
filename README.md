# Adaptive DSpark

**Choose a draft vocabulary on every decoding round.** An answer can start in Russian, switch to Python, then return to prose. A small router uses the current prefix and hidden states to select one of five vocabulary heads. All heads share a DSpark backbone and its KV cache. The target model always verifies with its full vocabulary.

[Paper](paper/main.pdf) · [Results and measurements](results/README.md) · [Reproduce the study](evaluation/README.md) · [LFM setup](docs/usage.md#lfm25-26b)

## Qwen3-1.7B on Apple M1 Pro

**Round reached 90.53 decode tokens/s, up 4.86% over fixed FR32** (86.33 tokens/s, paired 95% CI for the gain +3.80% to +5.83%). FR32 was the fastest fixed choice on calibration. Round won all 12 held-out blocks across 120 prompts and two passes. Choosing just once per answer reached 84.51 tokens/s.

The fastest method overall was **n-gram** at 94.17 tokens/s. DFlash2 led the three off-the-shelf neural drafters at 81.23. Round was fastest on code and math. On translation it reached only 0.744× the speed of greedy autoregressive decoding (AR).

![Decode speed relative to AR for translation, question answering, math and code](results/task-speed.svg)

With one request at a time, we pool output IDs after the first token, including subsequent EOS, over server decode seconds. Mean response time was 1.024 s for Round and 1.068 s for FR32, excluding startup and warm-up. Round matched AR token IDs and stop reasons on all 240 responses in this test. [All 14 methods, task checks and intervals](results/measurements.md)

On 12 separate prompts combining prose, Python and a walkthrough, Round gained 17.77% over making a single decision at the start. [Follow the choices inside one response](results/README.md#смена-словаря-внутри-ответа).

To check the measurements without downloading models, install NumPy as below and run `python3 -m evaluation.analyze --timing-only`.

## Quick start

The main example uses Qwen3-1.7B and its DSpark drafter, both Q8_0. Use an Apple Silicon Mac with Metal, Xcode Command Line Tools, CMake and Python 3.12. The two GGUFs and the pinned llama.cpp sources are downloaded on demand. The small router and candidate lists ship with this project.

```sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install numpy==2.2.6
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
| Qwen3-1.7B | [src/Qwen3-1.7B/](src/Qwen3-1.7B/) | [router/](artifacts/Qwen3-1.7B/router/) | [vocabularies/](artifacts/Qwen3-1.7B/vocabularies/) |
| LFM2.5-2.6B | [src/LFM2.5-2.6B/](src/LFM2.5-2.6B/) | [router/](artifacts/LFM2.5-2.6B/router/) | [vocabularies/](artifacts/LFM2.5-2.6B/vocabularies/) |

## Licensing

No license has been selected for the project's original code. See [model notices](artifacts/NOTICE.txt), the [Liquid AI license](artifacts/LFM2.5-2.6B/LICENSE-LiquidAI.txt) and the [llama.cpp license](src/LICENSE-llama.cpp.txt).
