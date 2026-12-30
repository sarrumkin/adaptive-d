# v1.1 · Task Routing

This version added the task type to the output language. It still chose once per response at K2/L2.

On the same 24 translation and QA prompts, throughput fell to **49.78 tokens/s from 50.66 in v1.0 (−1.74%)**. The extra rule did not help on this workload.

For open-ended generation, we added a Python head. Russian answers used Russian and the remaining answers used Full. On 36 new prompts, routing reached **63.24 tokens/s**. The same server with Full reached 60.27, a 4.92% gain for routing. We did not run v1.0 on these prompts.

[All versions](../../README.md#versions) · [Next, multiple output formats](../v1.2/README.md)

[Original release notes, code and measurements](https://github.com/sarrumkin/adaptive-dspark/blob/research-archive/experiments/adaptive-dspark/versions/v1.1/README.md)
