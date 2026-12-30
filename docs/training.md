# Training the router

[Inference](usage.md) uses the trained routers shipped with the repository. Training freezes the target and draft models. All three pairs use the same [features and selection rule](architecture.md), network architecture and [loss](../training/train.py).

Qwen’s [DSpark](../artifacts/Qwen3-1.7B/router/) and [DFlash2](../artifacts/Qwen3-1.7B/dflash2/) routers share vocabulary lists. Their draft states, proposals and round costs differ. We therefore repeated [label collection](../evaluation/dflash2/run.py), [training and calibration](../evaluation/dflash2/fit.py) for DFlash2. The weight file header identifies the intended drafter. LFM has its own tokenizer, lists, router weights and costs.

## One training example

Suppose the target continues the known prefix with `a b c d`. Full proposes `a b x y` and Python proposes `a b c z`. The target would accept two tokens from Full and three from Python. The network must predict that the Python head could recover the third token **before** computing either projection.

In teacher mode, Full and the verifier determine the next prefix. On Qwen all five heads draft from the same hidden states. The [labeler](../training/labels.py) counts matches up to the first difference. If a sequence ends after two matches, the accepted length may lie anywhere from two to four. We require an exact label for Full and mask unknown outcomes for other heads. During inference we run only the selected head.

The same 240 Qwen training prompts yielded 9,839 usable rounds for DSpark and 9,765 for DFlash2. On 60 separate calibration prompts, DSpark yielded 2,303 usable rounds out of 2,345. We retain short final rounds if the accepted length for Full is known. The original LFM pipeline reconstructed pruned proposals from the top 16 and skipped short final prefixes.

## Inputs and outputs

Each input contains 123 token features, the target state before the anchor and three draft states. Each hidden state has 2,048 values, giving 8,315 features in total. We estimate the mean and standard deviation on training data alone and clip standardized values to [−5, 5]. Scaling the five groups keeps the shorter lexical vector influential alongside the four large state vectors. The hidden layer has 64 ReLU units.

For each prefix length j from one to four the network emits nine logits, or 36 in total. A sigmoid converts each logit into a probability.

| Event | Outputs per j | When it contributes to the loss |
|---|---:|---|
| Stock · Full keeps the first j tokens | 1 | Every usable round |
| Miss · a pruned head loses the prefix | 4 | Full succeeds and the alternative outcome is known |
| Rescue · a pruned head keeps the prefix | 4 | Full fails and the alternative outcome is known |

A pruned head keeps j tokens with probability `stock × (1 − miss) + (1 − stock) × rescue`. Summing these probabilities over j gives the expected accepted prefix length. Weighted binary cross-entropy emphasizes rare events. The [training configuration](../training/hyperparameters.json) uses Adam, a 0.002 learning rate, 0.2 dropout and batches of 256 rounds.

## Calibration

1. Divide the total decode time of each constant vocabulary by its round count. Pool times and counts across all three 8K vocabularies before dividing. Among equal-width lists, only the predicted accepted length affects the choice.
2. At epochs 2, 4, 8, 12 and 16, estimate progress μ for each action as one target token plus the accepted prefix. Find λ such that maximizing `μ − λ·C` optimizes total expected progress divided by total cost.
3. [Select the epoch](../training/qwen.py) using a throughput estimate on Full prefixes. Sum one plus the lower bound on accepted length for the chosen heads, then divide by the total round cost. EOS or an output cap can remove the extra target token. The live benchmark measures actual output IDs and decode time.
4. Compare NumPy and C++ predictions and decisions on five development prompts. The [test protocol](../evaluation/protocols/dspark.md) uses different inputs.

## When a larger vocabulary pays off

On [DSpark calibration for Qwen3-1.7B](../artifacts/Qwen3-1.7B/router/model.json), FR32 cost 0.676 ms more per round than the pooled 8K price. At λ = 0.09798 tokens/ms, FR32 pays off if the network expects it to add more than 0.066 accepted tokens per round. Moving from FR32 to Full requires about 0.447 extra tokens. Both thresholds are rounded and device-specific.

The three specialists share a cost. On two prompts in Russian, the router might choose Spanish for a translation and Python for a function. It never needs a task label.

## Training files and the LFM run

The [shared MLX trainer](../training/train.py) reads raw float32 features `x` of shape `[N, 8315]` and integer labels `y` of shape `[N, 5, 2]`. The last axis holds lower and upper accepted-length bounds between zero and four. The head order is Full, FR32, Russian, Python, Spanish. The [Qwen reproduction guide](../evaluation/README.md) covers collection, training and verification.

LFM yielded 31,085 rounds from 800 responses to 528 unique prompts. We used two templates for 272 prompts. Calibration selected epoch 4. [Weights](../artifacts/LFM2.5-2.6B/router/weights.npz) · [Settings](../artifacts/LFM2.5-2.6B/router/model.json) · [Original method](https://github.com/sarrumkin/adaptive-dspark/blob/research-archive/experiments/adaptive-dspark/benchmarks/block-head-routing/learned-policy/methods.md)

To fit LFM from prepared data, run `python3 training/train.py train.npz --out candidate.npz` in an MLX environment. The legacy format stores `lex` and `offset` alongside a DYTRACE1 file for each NPZ. The split order is `archive`, `train`, `direct_train`. The script trains to the selected epoch. Cost calibration is separate. The original training states are outside this release.
