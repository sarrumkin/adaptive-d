# Adaptive-DFlash2 and the joint Qwen comparison

[Joint results](../../results/dflash2/README.md) · [Hypotheses H1–H5](../protocols/dflash2.md) · [Qwen vocabulary manifest](../../artifacts/Qwen3-1.7B/vocabularies/manifest.json)

This study trains a router for DFlash2, then measures both adaptive drafters against the same baselines on Qwen3-1.7B Q8_0. The main and HumanEval comparisons in Tables 3 and 5 come from these runs.

## Check the results offline

With [NumPy installed](../../README.md#verify-the-paper), run from the project root.

```sh
python3 -m evaluation.dflash2.replay
python3 -m evaluation.dflash2.report --check
```

The replay checks input and build digests, request order, counters, round boundaries, proposals, router decisions, label intervals and top-16 candidates on calibration prompts. It recomputes throughput and paired intervals, keeping both passes of each block together. The second command compares the regenerated summary and tables with the released files.

To rescore pass one, install [scoring dependencies](../scoring-requirements.txt) and Node.js and [prepare the inputs](../data/README.md). Code checks parse Python and invoke `node --check` for JavaScript. We did not run HumanEval functional tests.

```sh
python3 -m evaluation.dflash2.replay --rescore build/qwen --source tmp/inputs-cache/HumanEval.jsonl.gz
```

## One DFlash2 round

```mermaid
flowchart TD
    A["Verified prefix and anchor token"] --> B["DFlash2 · anchor and four masks"]
    A --> C["123 features and Qwen state before anchor"]
    B -->|"First three mask states"| R["Router · 8,315 → 64 → 36"]
    C --> R
    R -->|"One of five heads"| P["Qwen output projection"]
    B -->|"Four mask states"| P
    P --> T["Top 16 within the selected vocabulary"]
    T --> G["Map local indices to global token IDs"]
    G --> S["DFlash2 pair selector"]
    B -->|"Control vectors"| S
    A -->|"Global anchor ID"| S
    S --> D["Greedy four-token path"]
    D --> V["Qwen verifies with its full vocabulary"]
```

During label collection all five heads project the same hidden states. Full and the verifier determine the next prefix. During inference, `once` keeps the first choice while `round` makes a fresh choice each round. The selector tables retain every row, so the first token of the path can follow an anchor outside the chosen list.

## Run the trained router

The [DFlash2 router](../../artifacts/Qwen3-1.7B/dflash2/) and [shared Qwen vocabularies](../../artifacts/Qwen3-1.7B/vocabularies/) ship with the project. Follow the [demo instructions](../../docs/usage.md#adaptive-dflash2) to build the separate `build/dflash2/` runtime. Place `--drafter dflash2` before the subcommand. The default drafter is DSpark.

The [Qwen modes](../../docs/usage.md#qwen-vocabulary-modes) support five constant lists, `once`, `round` and two restricted choices. DFlash2 always uses K4/L4.

## Repeat training and measurements with ORX

Use a separate local worktree and a local ORX project. Each launch reads a specific committed source revision. The [run manifest](../../results/dflash2/runs.json) lists the original pilot, training and measurement commits. For an independent repeat, start with the pre-training sources and keep the new policy and results separate. The collector refuses to replace an existing release with a different run.

Follow [Qwen preparation](../README.md#repeat-the-six-stages-on-apple-silicon) through the input preparation command. Use Python 3.12.7 in `build/qwen/env` with the [evaluation dependencies](../requirements.txt). Node.js must be on the executable search path. All ORX snapshots need access to the same cache.

| Environment variable | Purpose |
|---|---|
| `ADAPTIVE_CACHE` | Absolute path to the build directory containing `qwen/{env,models,inputs,vocabularies,llama.tar.gz}`. Set this in the launch environment for isolated snapshots. |
| `HUMANEVAL_SOURCE` | HumanEval input archive. Defaults to `$ADAPTIVE_CACHE/../tmp/inputs-cache/HumanEval.jsonl.gz`. |
| `DFLASH2_WORK` | Build cache, default `~/Library/Caches/adaptive-dflash2`. A source digest selects its subdirectory. |

Run these stages sequentially on a plugged-in machine with Metal idle. Avoid a concurrent server build. A retry repeats warm-up and the whole interrupted cell. Only one completed attempt contributes.

| `STAGE` | Workload | Outputs for the next revision |
|---|---|---|
| `pilot` | Build, five development prompts in nine modes, ten pilot prompts in four modes | Checks on 12 rounds, profile and engine hashes |
| `learn` | Calibration, labels, 16 MLX epochs and policy checks on development and calibration inputs | Weights with the `QDFK4v01` header, costs, λ, selected controls and frozen settings |
| `main` | Two passes on 120 prompts and Mixed | Timings, decisions and first-pass scores |
| `python` | Two passes on 164 HumanEval tasks | Timings and three predefined subsets |

Create one experiment per stage. `PROJECT`, `EXP` and `RUN` refer to the UUIDs of the local project, experiment and completed run. Check the experiment revision before launching. Commit the new policy locally after `learn` so the two evaluation stages use it.

```sh
orx create-experiment "$PROJECT" --baseline --title "DFlash2 $STAGE" --run-command "sh evaluation/dflash2/local.sh $STAGE"
python3 -m evaluation.dflash2.plan "$STAGE" --experiment "$EXP"
orx exp run "$EXP" --backend local --estimate
orx exp run "$EXP" --backend local
orx exp status "$EXP" --json
orx logs "$RUN"
python3 -m evaluation.dflash2.collect "$RUN" --experiment "$EXP"
```

[The collector](collect.py) checks status, revision, protocol, stage completion and every file digest. Full diagnostics stay in the local ORX snapshot. The portable export includes output IDs, timings, compact events, labels, checksums and weights. The original DSpark cache remains unchanged. After all four stages, `python3 -m evaluation.dflash2.report` rebuilds the measurement tables.
