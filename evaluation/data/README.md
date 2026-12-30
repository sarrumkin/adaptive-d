# Qwen3 data and draft vocabularies

The release contains four ordered ID lists, a compact table of lexical features, the original Mixed tasks and the information needed to reconstruct the other prompts. The target model keeps its entire vocabulary.

[prompts.json](prompts.json) contains the original multilingual instructions and development prompts. [mixed.json](mixed.json) supplies the bilingual tasks and examples. These are experimental inputs. Changing their wording or whitespace changes the token IDs checked against the [input manifest](manifest.json). The Python and JavaScript tasks share one instruction template with [HumanEval](../humaneval/panel.py).

## Reproduce the inputs

Run these commands at the repository root. The reference environment is CPython 3.12.7. Downloads use curl.

```sh
python3 -m pip install -r evaluation/data/requirements.txt
python3 evaluation/data/prepare.py --out build/qwen --cache tmp/inputs-cache --download
python3 -m unittest discover -s tests -p 'test_qwen_data.py' -v
```

This downloads the tokenizer and panel sources, verifies their SHA-256 digests and creates `build/qwen/inputs/` and `build/qwen/vocabularies/`. Model weights are unnecessary. Omit `--download` for offline use. The cache is a flat directory with the filenames in [sources.json](sources.json) plus `tokenizer.json` from [artifacts/assets.json](../../artifacts/assets.json). Point `QWEN_DATA_CACHE` at a custom cache for the two panel tests.

For the runner alone, NumPy and the [bundled files](../../artifacts/Qwen3-1.7B/vocabularies/) suffice.

```sh
python3 src/Qwen3-1.7B/qwen_vocabulary.py --out build/qwen/vocabularies
```

To audit the vocabulary construction as well, review the [corpus terms](#sources-and-terms) and run the complete preparation in a separate directory.

```sh
python3 evaluation/data/prepare.py --rebuild-vocab --download \
    --cache tmp/inputs-cache --out build/qwen-audit
```

This also reads the four vocabulary corpora. It checks document and token counts, byte-identical ID lists, exact flags and fence patterns, and the complete log-rank vector (relative tolerance `1e-15` for platform differences). The runner always gets the checked-in ranks for byte-identical output. Source archives and raw prompts stay local.

## Panel

| Family | Variants in one block | Train | Calibration | Test |
|---|---|---:|---:|---:|
| Translation | FLORES-200, English → Russian, Russian → Spanish, Spanish → German | 72 | 18 | 36 |
| QA | XQuAD, Russian and German | 48 | 12 | 24 |
| Math | MGSM, Russian, Spanish and Japanese | 72 | 18 | 36 |
| Code | HumanEval Python and the matching MultiPL-E JavaScript task | 48 | 12 | 24 |
| Total | Ten prompts per block | 240 | 60 | 120 |

**Sampling unit.** Each block keeps all versions of a source item together. Across train, calibration and test, FLORES article URLs, XQuAD titles, MGSM row numbers and HumanEval task numbers are disjoint. FLORES passages use two consecutive `devtest` sentences from one article. FLORES and MGSM rows count from one. HumanEval keeps its original task number.

**Historical exclusions.** [previous.tsv](previous.tsv) records the source IDs of 84 blocks from the earlier Qwen study. The first 24 training and six calibration blocks retain their earlier order and token IDs. [manifest.json](manifest.json) pins the original revision, its three TSVs and the current input hashes. To check the 840 historical prompts without access to the old branch, the builder reconstructs each row and hashes the sorted lines `split TAB block TAB id TAB group_sha256 TAB prompt_sha256` joined with a newline.

**New evaluation.** For each family, [panel.py](panel.py) sorts candidate IDs by SHA-256 of `20261228/family/id`, skipping previous IDs and source groups. The hash uses a zero-based passage offset for FLORES. The recorded passage numbers are one-based. XQuAD has exhausted the available titles. The new test reuses twelve titles from the earlier test, with a different paragraph and question in **both** languages. Training and calibration share no titles with this test. Each XQuAD context has at most 1,200 tokens. Every aligned FLORES passage has 45–1,000 characters in each of the four evaluation languages. In-block permutations use Python's seeded shuffle.

**Mixed.** [mixed.json](mixed.json) defines twelve independent tasks, six in Russian and six in Spanish. Each asks for an explanation in the given language, one Python function in a fenced block, then a walkthrough of the first example in that language. Each task forms its own block. The prompt shows three calls and expected outputs. Its reference records the language, function name, those three examples and three further tests withheld from the prompt. [The tests](../../tests/test_qwen_data.py) independently verify all 72 expected outputs. Checking the proposed function and checking the requested explanation and walkthrough are separate judgments.

Each split has a JSON array with `block`, `position`, `id`, `family`, `prompt` and `tokens`. Both indices start at zero. [render](./__init__.py) applies a single Qwen3 user turn with thinking disabled and no BOS. The generation cap is 128 tokens on the main panel and 512 on Mixed. The associated `*-refs.json` maps IDs to a translation, answer list, numeric string or Mixed reference. Code references are null because those tests use the original source task IDs. The generated `panel.tsv` records hashes of UTF-8 prompts and little-endian int32 token sequences.

## The five draft choices

| Choice | Qwen3 rows | Qwen3 source | Difference from LFM v2.0 |
|---|---:|---|---|
| Full | 151,936 | All physical output rows, implicit | LFM has 128,000 physical rows |
| FR32 | 32,768 | 4,096 eligible UltraChat dialogues plus 4,985 FLORES `dev` sentences | LFM counted 16,384 training dialogues from UltraChat alone |
| Russian | 8,192 | 60,964 editorial summaries from the training split | LFM combined normalized editorial and 96 teacher-generated summary histograms with weights 0.7 and 0.3. Qwen uses the editorial histogram alone |
| Python | 8,192 | 167 files from CPython 3.13.0 | Same subset, retokenized |
| Spanish | 8,192 | 14,186 sentences from UD Spanish-GSD | Same training sentences, retokenized |

Each file starts with the 14 Qwen tokenizer special IDs (151643–151656), then the remaining IDs in descending corpus frequency with smaller IDs first on ties. LFM used five reserved IDs in its specialists and sorted FR32 directly by frequency. No LFM IDs enter the Qwen lists. Qwen FR32 matches the previous Qwen `shortlist.i32` byte for byte. The [vocabulary manifest](../../artifacts/Qwen3-1.7B/vocabularies/manifest.json) includes the four list digests and corpus counts.

[The builder](vocabulary.py) encodes each message, sentence, summary or Python file separately, without added tokens. It excludes complete UltraChat conversations containing an exact prompt or payload match. FLORES excludes all 96 reserved article URLs and matching sentences. The same full-document check runs on each specialist corpus. Matching uses NFKC, case folding and collapsed whitespace. This checks exact matches and known source relationships. It cannot rule out paraphrases or contamination in model pretraining.

FLORES counts use English, Russian, Spanish, German and Japanese. CPython includes top-level `Lib/*.py` and the `collections`, `json`, `re` and `tomllib` subtrees, excluding directories named `test` or `tests`. Spanish uses each `# text = ` record. Russian uses each training row's `summary` field.

**Binary layout.** Each `.i32` list contains global signed little-endian int32 IDs. [The packer](../../src/Qwen3-1.7B/qwen_vocabulary.py) writes `lexicon.bin` without a header. With `V = 151936` the sections are `float64[V]` natural logs of one-based FR ranks, `float32[V,17]` rows in C order, and `S6[V]` NUL-padded backtick patterns. Each row contains log rank, four membership flags in table order, and the twelve LFM character indicators. Backtick patterns collapse each run of other characters to a space to recognize Markdown fences across token boundaries. The tokenizer defines 151,669 entries. The remaining 267 model rows rank last, have empty text and belong only to Full.

## Sources and terms

The files listed below are fetched from the original projects. Their terms apply to the respective source material.

| Source | Published terms |
|---|---|
| [Qwen3-1.7B tokenizer](https://huggingface.co/Qwen/Qwen3-1.7B) | Apache 2.0 |
| [FLORES-200, NLLB Team](https://github.com/facebookresearch/flores#licenses) and [XQuAD, DeepMind](https://github.com/google-deepmind/xquad#license) | CC BY-SA 4.0 |
| [MGSM, Shi et al.](https://github.com/google-research/url-nlp/tree/main/mgsm) | The upstream [dataset README](https://raw.githubusercontent.com/google-research/url-nlp/main/mgsm/README.md) lists no separate data license |
| [HumanEval, OpenAI](https://github.com/openai/human-eval), [MultiPL-E, NuPRL](https://huggingface.co/datasets/nuprl/MultiPL-E) and [UltraChat 200k, HuggingFaceH4](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) | MIT |
| [Gazeta v2, Ilya Gusev](https://huggingface.co/datasets/IlyaGusev/gazeta#licensing-information) | The dataset card lists the license as unknown and specifies personal, non-commercial use of the news texts |
| [CPython 3.13](https://docs.python.org/3.13/license.html) | PSF License Version 2 and the listed notices for incorporated software |
| [Universal Dependencies, Spanish-GSD](https://universaldependencies.org/treebanks/es_gsd/index.html) | CC BY-SA 4.0 |
