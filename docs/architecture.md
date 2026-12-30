# How Adaptive D selects a vocabulary

A response can start with a Russian explanation, switch to Python, then return to prose. The Russian and Python lists each contain 8,192 tokens, but their contents differ. **Adaptive Vocabulary Routing (AVR)** lets the drafter change lists before every draft block. The target model verifies proposals with its full vocabulary.

A **round** includes drafting and verification. The **anchor** is the last confirmed token when a round starts. Both drafters select a vocabulary before the output projection. On Qwen they share lists, with separate router weights and measured costs. On LFM we evaluated DSpark.

## One Adaptive-DSpark round

DSpark uses the confirmed prefix and target states to prepare four draft states. The router selects one candidate list for the entire block. The same list indexes two projections and the map back to global token IDs. The diagram shows one draft position. After the first proposal, each Markov correction uses the preceding proposed token.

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

Blue marks the routing decision. Green marks operations that depend on the vocabulary. The five heads share the draft backbone and KV cache. Inference computes only the selected head. During [label collection](training.md), all five heads propose continuations from the same prefix.

## One Adaptive-DFlash2 round

DFlash2 finds the 16 highest-scoring candidates at each position **within the selected vocabulary**. Filtering a global top 16 afterwards could discard every candidate. DFlash2 maps the local indices back to global IDs before scoring adjacent pairs. Both selector tables keep their original rows so the anchor can fall outside the selected list.

[Round diagram](../evaluation/dflash2/README.md#one-dflash2-round) · [Pair selector](../src/Qwen3-1.7B/dflash2/qrouter-dflash2.h) · [Comparison with DSpark](../results/dflash2/README.md)

## The router

The network receives 123 features of known tokens, the target state just before the anchor and the first three draft states before projection. Reading the target state at the confirmed boundary prevents a rejected suffix from becoming part of the next decision. The network receives no task label.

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

For each head, the network estimates four probabilities. Each is the chance that the target accepts at least the first one, two, three or four tokens in order. Their sum ℓᵢ is the expected accepted prefix length, between zero and four. The target typically adds one token, giving expected progress μᵢ = 1 + ℓᵢ.

The router maximizes `μᵢ − λ·Cᵢ`. The measured round cost Cᵢ is in milliseconds and λ is in tokens per millisecond. A larger vocabulary pays off if the extra accepted tokens cover its additional cost. Russian, Python and Spanish share a price, so the predicted length alone determines the choice among them.

## Controls

- **Full** and **Pruned-Fixed** always use one vocabulary. **Route once** (`--mode once`) keeps the first network decision. **AVR** (`--mode round`) reconsiders it every round.
- On Qwen, `general` restricts the network to Full and FR32. The `specialists` mode lets it choose only among the three 8K lists. Both use the same trained weights, costs and λ.
- **K4** generates four proposals. By default **L4** allows the target to verify up to four of them. DSpark also supports `--verification l2`. DFlash2 requires L4. The remaining output budget can shorten the last block.

[Qwen runtime](../src/Qwen3-1.7B/router/qrouter.cpp) · [Features and policy](../src/Qwen3-1.7B/router/qrouter-policy.h) · [LFM runtime](../src/LFM2.5-2.6B/router/live-k4.cpp) · [Building vocabularies](pruning.md)
