#!/bin/sh
# Read local assets, leave measurements inside the isolated ORX source snapshot.
set -eu
cache=${ADAPTIVE_CACHE:-"$HOME/Documents/ChatGPT/Speculative Decoding/build"}
exec "$cache/qwen/env/bin/python" -Bu -m evaluation.humaneval.run --work "$cache/qwen" "$@"
