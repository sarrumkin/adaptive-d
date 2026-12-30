# v1.0 · Language Routing

This early LFM version made one decision per request with two proposed tokens and a verification limit of two (K2/L2).

The FLORES or XQuAD template determined the output language. English responses used EN and Russian responses used RU. The head stayed fixed for the entire answer.

On 24 prompts, language routing reached **50.66 decode tokens/s**. The best fixed bilingual list, MIX, reached 48.06, a 5.41% difference. Mean elapsed time for a queue of four requests increased from 7.77 to 8.28 seconds. These results leave the benefit after switching costs unresolved.

[All versions](../../README.md#versions) · [Next, routing by task](../v1.1/README.md)

[Original release notes, code and measurements](https://github.com/sarrumkin/adaptive-dspark/blob/research-archive/experiments/adaptive-dspark/versions/v1.0/README.md)
