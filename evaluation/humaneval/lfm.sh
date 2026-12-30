#!/bin/sh
# Stage only the build inputs. Leave the source repository and the asset cache intact.
set -eu
cache=${ADAPTIVE_CACHE:-"$HOME/Documents/ChatGPT/Speculative Decoding/build"}
python="$cache/qwen/env/bin/python"
export PATH="/opt/homebrew/bin:$PATH"
echo '::orx:: {"phase":"build","step":0,"of":1,"unit":"builds"}'
"$python" -Bu -c 'from evaluation.engine import ready; ready()'
mkdir -p build
stage="$(mktemp -d "$PWD/build/lfm.XXXXXXXX")"
mkdir -p "$stage/src" "$stage/artifacts"
cp -R scripts "$stage/"
cp -R src/LFM2.5-2.6B src/__init__.py "$stage/src/"
cp artifacts/assets.json "$stage/artifacts/"
patch -d "$stage" -p1 < evaluation/humaneval/lfm.patch
"$python" -Bu "$stage/scripts/build.py" --archive "$cache/llama.cpp.tar.gz" -j 3
echo '::orx:: {"phase":"build","step":1,"of":1,"unit":"builds"}'
LFM_BENCH_BUILD="$stage/build" "$python" -Bu -m evaluation.humaneval.lfm --work "$cache" "$@"
