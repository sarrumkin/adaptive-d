#!/bin/sh
# Usage: sh engine/build.sh /path/to/work [metal|build]
set -eu
mkdir -p "$1"
WORK=$(cd "$1" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
MODE=${2:-metal}
case "$MODE" in
  metal) TREE="$WORK/patched" ;;
  build) TREE="$WORK/llama" ;;
  *) exit 2 ;;
esac
REV=7b923e60af99239b876f33c192b736623ab573cf
TAR="$WORK/llama.tar.gz"
if [ ! -f "$TAR" ]; then
  curl --fail --location --retry 3 "https://codeload.github.com/ggml-org/llama.cpp/tar.gz/$REV" -o "$TAR"
fi
echo "f9de435f3b356d0be32198a3db551c100dcf2f6a4c85afb9c0f69a986a422fc0  $TAR" | shasum -a 256 -c -
if [ -e "$TREE" ]; then
  echo "Source tree already exists. Choose a clean working directory." >&2
  exit 2
fi
mkdir "$TREE"
tar -xzf "$TAR" --strip-components=1 -C "$TREE"
if [ "$MODE" = metal ]; then
  (cd "$TREE" && patch -p1 < "$HERE/llama.patch")
  cp "$HERE/qrouter.cpp" "$HERE/qrouter.h" "$TREE/src/"
fi
cmake -S "$TREE" -B "$WORK/$MODE" -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON \
  -DLLAMA_BUILD_COMMIT="$REV" -DLLAMA_BUILD_NUMBER=0 -DLLAMA_USE_PREBUILT_UI=OFF \
  -DGGML_METAL=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_OPENSSL=OFF -DGGML_CCACHE=OFF
nice -n 10 cmake --build "$WORK/$MODE" --target llama-server -j 5
