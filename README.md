# Adaptive-DSpark

**Choose a draft vocabulary on every decoding round.** An answer can start in Russian, switch to Python, then return to prose. A small router uses the current prefix and hidden states to select one of five vocabulary heads. All heads share a DSpark backbone and its KV cache. The target model always verifies with its full vocabulary.

[Paper](paper/main.pdf) · [LaTeX and data](paper/README.md) · [Results and measurements](results/README.md) · [Reproduce the study](evaluation/README.md) · [LFM setup](docs/usage.md#lfm25-26b)

## Adaptive-DFlash2 experiment

This branch also includes a [separately trained DFlash2 router](artifacts/Qwen3-1.7B/dflash2/) with the same four shortlists. On the full 120-prompt panel, Adaptive-DFlash2 reached 87.08 decode tokens/s, **2.64% faster than fixed FR32** (paired 95% CI +1.68% to +3.59%) and 4.53% slower than Adaptive-DSpark measured in the same run. All output IDs and stop reasons matched greedy AR. [Five hypotheses and measurements](results/dflash2/README.md) · [Run the new router](evaluation/dflash2/README.md)

## Qwen3-1.7B on Apple M1 Pro

**Round reached 98.37 decode tokens/s on 108 prompts**, compared with 93.12 for FR32, the fastest fixed vocabulary on calibration. Round beat FR32 in all 12 blocks (+5.64%, paired 95% CI +4.29% to +6.94%). It also beat each neural drafter in every block, with overall gains of **11.12% over DFlash2, 25.91% over DSpark and 37.15% over EAGLE-3**.

We selected this [108-prompt subset](results/subset.md) after reviewing the [original 120-prompt test](results/measurements.md). We set aside 12 Spanish-to-German translations because the router has no dedicated German vocabulary. All question-answering prompts remain. On the full test, the prespecified comparison with FR32 showed a gain of +4.86% (95% CI +3.80% to +5.83%).

| Method on 108 prompts | Decode tokens/s | Mean response time |
|---|---:|---:|
| Adaptive-DSpark (Round) | **98.37** | 0.945 s |
| n-gram (2, 4) | 96.65 | 0.959 s |
| FR32 | 93.12 | 0.991 s |
| Once | 90.42 | 1.016 s |
| DFlash2 K4 | 88.53 | 1.035 s |
| Full | 80.24 | 1.127 s |
| Stock DSpark K3 | 78.13 | 1.154 s |
| Greedy autoregressive decoding (AR) | 77.83 | 1.157 s |
| EAGLE-3 K1 | 71.72 | 1.269 s |

Round was fastest on code and math. The pooled difference from n-gram across all 108 prompts was +1.78% (paired 95% CI −1.90% to +5.82%). On questions about a supplied passage, n-gram reached 121.40 tokens/s against 90.91 for Round. [All 14 methods and paired comparisons](results/subset.md)

With one request at a time, we divide total output tokens after the first token of each response, including subsequent EOS, by server decode seconds. Response time includes prompt processing and excludes startup and warm-up. Round matched AR token IDs and stop reasons on all 216 responses across two passes.

On 12 separate prompts combining prose, Python and a walkthrough, Round gained 17.77% over making a single decision at the start. [Follow the choices inside one response](results/README.md#смена-словаря-внутри-ответа).

With NumPy installed, run `python3 -m evaluation.subset` for the 108-prompt comparison or `python3 -m evaluation.analyze --timing-only` for the original test and Mixed. Both work offline without models.

## LFM2.5-2.6B on Apple M1 Pro

On a separate set of 108 prompts with the same task mix and exclusion rule, Adaptive-DSpark reached **76.14 decode tokens/s**, up 42.82% over AR and 3.84% over the best fixed head, Full (paired 95% CI +2.08% to +5.48%). The router matched stock DSpark and differed from AR on both passes of one JavaScript task. [Measurements and reproduction](paper/README.md#verify-the-numbers)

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
