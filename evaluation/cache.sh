# Source from a benchmark entry point at the repository root. ORX runs in
# a separate checkout, so its environment must point to the prepared cache.
cache=${ADAPTIVE_CACHE:-"$PWD/build"}
python="$cache/qwen/env/bin/python"
if [ ! -x "$python" ]; then
    printf 'Missing evaluation environment at %s\n' "$python" >&2
    printf '%s\n' 'Set ADAPTIVE_CACHE to the prepared build directory. See evaluation/README.md.' >&2
    exit 1
fi
