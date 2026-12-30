#!/bin/sh
# Local ORX entry point. Run one launch at a time on the same Metal host.
set -eu
base=${ADAPTIVE_CACHE:-"$HOME/Documents/ChatGPT/Speculative Decoding/build"}
work=${DFLASH2_WORK:-"$HOME/Library/Caches/adaptive-dflash2"}
source=${HUMANEVAL_SOURCE:-"$base/../tmp/inputs-cache/HumanEval.jsonl.gz"}
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export PATH="/opt/homebrew/bin:/usr/local/bin:$PATH"
exec /usr/bin/caffeinate -s "$base/qwen/env/bin/python" -Bu -m evaluation.dflash2.run "$1" \
    --work "$work" --cache "$base/qwen" --source "$source"
