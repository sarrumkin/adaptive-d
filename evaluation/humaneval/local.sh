#!/bin/sh
# Read local assets, leave measurements inside the isolated ORX source snapshot.
set -eu
. ./evaluation/cache.sh
exec "$python" -Bu -m evaluation.humaneval.run --work "$cache/qwen" "$@"
