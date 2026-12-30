#!/bin/sh
# Build the Qwen backend from a checksum-verified source archive. To build offline,
# place llama.tar.gz in the build directory before running this script.
set -eu

jobs=${JOBS:-3}
case "$jobs" in
    *[!0-9]*|0*) echo "JOBS must be a positive integer" >&2; exit 1 ;;
esac

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
mkdir -p "${1:-$root/build/qwen}"
work=$(cd "${1:-$root/build/qwen}" && pwd)
tree=$work/patched
archive=$work/llama.tar.gz
marker=.adaptive-dspark-qwen
if [ -e "$tree" ] && { [ -L "$tree" ] || [ ! -f "$tree/$marker" ]; }; then
    echo "Refusing to overwrite an unmanaged source directory: $tree" >&2
    exit 1
fi

source_info=$(python3 - "$root/artifacts/assets.json" <<'PY'
import json
import sys
from pathlib import Path

source = json.loads(Path(sys.argv[1]).read_text())["qwen"]["source"]
print(source["url"], source["sha256"])
PY
)
url=${source_info% *}
digest=${source_info##* }
rev=${url##*/}

stage=$(mktemp -d "$work/qwen-build.XXXXXXXX")
trap 'rm -rf "$stage"' EXIT
if [ ! -f "$archive" ]; then
    curl --fail --location --retry 3 "$url" -o "$stage/llama.tar.gz"
    (cd "$stage" && echo "$digest  llama.tar.gz" | shasum -a 256 -c -)
    mv "$stage/llama.tar.gz" "$archive"
else
    (cd "$work" && echo "$digest  llama.tar.gz" | shasum -a 256 -c -)
fi

# Always patch a pristine tree. Retain the CMake object cache across builds.
tar -xzf "$archive" --strip-components=1 -C "$stage"
(cd "$stage" && patch -p1 < "$here/patches/llama.cpp.patch")
cp "$here"/router/qrouter*.h "$here/router/qrouter.cpp" "$stage/src/"
case "${2:-dspark}" in
    dspark) ;;
    dflash2)
        cp "$here/dflash2/qrouter-dflash2.h" "$stage/src/"
        (cd "$stage" && patch -p1 < "$here/patches/dflash2.patch")
        ;;
    *) echo "Second argument must be dspark or dflash2" >&2; exit 1 ;;
esac
echo "$rev" > "$stage/$marker"
if [ -e "$tree" ]; then
    rm -rf "$tree"
fi
mv "$stage" "$tree"
trap - EXIT

export GIT_CEILING_DIRECTORIES="$work"
cmake -S "$tree" -B "$work/metal" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
    -DLLAMA_BUILD_COMMIT="$rev" -DLLAMA_BUILD_NUMBER=0 -DLLAMA_USE_PREBUILT_UI=OFF \
    -DGGML_METAL=ON -DGGML_ACCELERATE=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_SERVER=ON \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF
nice -n 10 cmake --build "$work/metal" --target llama-server -j "$jobs"
echo "$work/metal/bin/llama-server"
