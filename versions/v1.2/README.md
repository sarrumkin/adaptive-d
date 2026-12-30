# v1.2 · Multidomain Routing

This version added a Spanish vocabulary, quotation handling and format checks. Unsupported requests used Full. The router chose once before generation at K2/L2.

On the first 100 prompts, rules with language detection reached **63.93 tokens/s vs. 63.74** for stock DSpark (+0.30%). The final version reached **63.13 vs. 61.26 tokens/s (+3.06%)** on a separate set of 60 prompts. The change in workload prevents attributing the difference in gains to a single revision.

All v1 versions kept their first choice even when a response switched from prose to code.

[All versions](../../README.md#versions) · [Next, choosing at every round](../v2.0/README.md)

[Original release notes, code and measurements](https://github.com/sarrumkin/adaptive-dspark/blob/research-archive/experiments/adaptive-dspark/versions/v1.2/README.md)
