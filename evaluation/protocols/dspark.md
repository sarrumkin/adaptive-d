# Adaptive-DSpark v2.0 on Qwen3-1.7B

[Protocol archive](README.md#provenance) · [Results](../../results/dspark/README.md) · [Reproduction](../README.md#original-dspark-study-on-qwen)

## Hypothesis and controls

Choosing vocabulary contents and width before every round may outperform keeping one vocabulary for the whole queue. The primary comparison pits **Round** (Adaptive-DSpark) against the fastest of five constant vocabularies on calibration, with both methods using the same K4/L4 engine. Success requires a positive gain on the independent test and a paired 95% interval with a lower bound above zero. A nonpositive estimate contradicts the expected gain on this panel. An interval crossing zero leaves the direction uncertain.

The following secondary comparisons are descriptive.

- **Static pruning.** Compare every fixed shortlist with Full in our engine. Compare Full with stock DSpark K4 on calibration prompts to estimate implementation effects.
- **Specialization.** Compare Round with a choice restricted to Full and FR32 using the same weights and λ. Compare choosing among three 8K lists with the fastest fixed 8K head. The latter holds width constant while changing list contents.
- **Repeated selection.** Compare Round with Once, which keeps the first decision for the entire answer. Repeat this comparison on Mixed.

## Platform and timing

Use an Apple M1 Pro with 16 GiB on AC power, llama.cpp `7b923e60af99239b876f33c192b736623ab573cf`, Metal and Q8_0 weights. Start a fresh process for every block and mode. Use a single slot and request, a 2,048-token context, no context shifting, prompt reuse or prefix caching, flash attention, one thread for each CPU option and GPU layers. Run one warm-up of up to 24 tokens. Use the standard Qwen3 single-turn template with thinking disabled, greedy generation and seed 42. Stop at EOS or 128 output tokens, extended to 512 for Mixed.

The primary metric is pooled decode tokens per second (TPS). Sum `max(output ID count − 1, 0)` across requests and divide by total server `predicted_ms` converted to seconds. Count EOS after the first ID. Timed work includes selection, head switching and verification. Exclude initialization, warm-up, prompt processing and the first ID. Separately time the full response from sending the local HTTP request to parsing the final response. Record startup and warm-up separately. The study covers resident heads for one drafter. Switching models and processing an entire queue including loading are outside scope.

Run one ORX measurement at a time. Check AC power, critical memory pressure and CPU limits before and after each series. After an infrastructure failure, repeat the entire unfinished block for that mode and preserve all attempts. Rotate method order by `floor(block index × method count / block count)` starting at index zero. Reverse that order on pass two. Keep prompt order fixed within each block. Require a complete matrix for comparison and account for incomplete attempts separately.

## Inputs and split

| Split | Blocks | Prompts | Passes | Use |
|---|---:|---:|---|---|
| train | 24 | 240 | 1 | Fitting and normalization |
| cal | 6 | 60 | 1 per configuration | Parameter selection and transfer check |
| test | 12 | 120 | 2 | Primary evaluation |
| mixed | 12 | 12 | 2 | Within-response transitions |

Each standard block contains three FLORES-200 translations (en→ru, ru→es, es→de), one XQuAD question in Russian and German, one MGSM problem in Russian, Spanish and Japanese, one HumanEval Python function and its MultiPL-E JavaScript version. Mixed has one original prompt per block, six Russian and six Spanish. Each requests an explanation, a Python function and a walkthrough in the original language.

Freeze inputs, splits, provenance and order with digests before measurement. Check for duplicate source groups, language variants, questions and paragraphs. Report repeated XQuAD articles separately. Earlier training and calibration inputs may be reused. Test prompts are new.

## Methods and calibration

1. **Verify.** On separate development prompts, check templates, IDs and round boundaries. Compare all Full and teacher proposals against stock DSpark K4. Reconstruct the four compact projections on the CPU for 12 rounds and check the 123 features against the observable prefix. Investigate discrepancies before labeling. Check n-gram on a repeated sequence.
2. **Teacher.** Full drives generation. Evaluate all five heads on identical states. Compare each proposal with the target continuation until the first mismatch or four matches. For truncated continuations, the lower bound is the number of known matches and the upper bound is four. Exclude rounds with uncertain Full length. Mask only unknown events for other heads. Keep training and calibration labels separate.
3. **Calibrate.** Measure AR, ngram-simple with (N, M) = (2, 4), (3, 6), (4, 8) and min-hits 1, stock DSpark K1–8, DFlash2 K1–7 and EAGLE-3 K1–7 with no probability threshold. Separately measure Full (151,936), FR32 (32,768), Russian, Python and Spanish (8,192 each). Within each family, select by pooled TPS and take the first configuration on ties. Round cost in milliseconds is total `predicted_ms` divided by round count. Pool times and counts across the three 8K lists so price depends only on width.
4. **Train.** Retain the LFM v2.0 retention objective. Use 123 prefix features, the target state before the anchor and three DSpark states, each hidden state with 2,048 entries. Exclude task names, references and future tokens. Train only the router (8,315 inputs, 64 ReLU units, 36 outputs). Use weighted binary cross-entropy for four stock, 16 miss and 16 rescue events. Use Adam, learning rate 0.002, regularization 0.000003, dropout 0.2, batch size 256 and seed 20261220. For epochs 2, 4, 8, 12 and 16, compute μ as one plus the sum of the probabilities of accepting the first j tokens for j = 1 to 4. Use Dinkelbach iterations on calibration predictions to find λ maximizing total expected progress per millisecond. Select `argmax(μ − λC)`. Choose the epoch with the largest sum of observed lower bounds on progress divided by total cost on calibration data. Break ties in favor of the earlier epoch.
5. **Validate.** Compare Python and C++ on development inputs. Interleave live Round, Once, Round without specialists (`general`), Round restricted to 8K (`specialists`) and the best fixed choice on calibration prompts. Freeze the configuration for a gain above 3%. At 0–3%, inspect stability across blocks. A loss allows one justified revision with the reason and first estimate saved in a separate ORX node. Freeze all settings and digests before testing. No further tuning on test outcomes.
6. **Test and Mixed.** Before rotation the test order is AR, the winners for n-gram, DSpark, DFlash2 and EAGLE-3, Full, FR32, Russian, Python, Spanish, Once, Round, general and specialists. Mixed uses AR, best fixed, best fixed 8K, Once, Round, general and specialists. Keep only the first occurrence of duplicate fixed choices. Compute one output head per round outside teacher mode. Use the same configuration and weights on both panels.

## Checks and interpretation

Use the block as the sampling unit. Draw 50,000 paired block samples with replacement and seed 20261228. Keep both passes of each block together. Recompute the pooled TPS ratio and report the 2.5th and 97.5th percentiles of the percentage gain. Report passes, task families, losses, within-response switches and decisions by actual Mixed region separately.

Compare each paired response with AR on token IDs and stop reason, separately and jointly. Keep differences in the primary estimate. Claim output identity only for the verified responses and only if there are no differences.

Independently score the first pass with translation chrF2, normalized XQuAD answer matching, the last integer at EOS for MGSM, and syntax and function name for code. Mixed requires an explanation, one Python block with the requested function and a walkthrough after the block. Structural checks cannot establish functional correctness. Do not execute generated code on the host.
