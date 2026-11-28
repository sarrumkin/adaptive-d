#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/../../../.." && pwd)"
series="$project_root/experiments/dspark-round-cost/lfm-llama-k3-training/shortlist"
archive="$project_root/tmp/lfm25-local-runtime/llama-source-b11201.tar.gz"
source_dir="$project_root/tmp/lfm-shortlist-source"
build_dir="$project_root/tmp/lfm-shortlist-build"

expected_archive=dbc523f59e43c2d4ade94450745c3d6e4e5584191c55c8f78f871a6d438ed3ff
actual_archive="$(shasum -a 256 "$archive" | awk '{print $1}')"
test "$actual_archive" = "$expected_archive"

if [[ ! -f "$source_dir/src/models/dflash.cpp" ]]; then
    mkdir -p "$source_dir"
    tar -xf "$archive" -C "$source_dir" --strip-components=1
fi

if ! grep -q 'dspark_native_d2t()' "$source_dir/src/models/dflash.cpp"; then
    patch -d "$source_dir" -p1 < "$series/dflash-shortlist.patch"
fi

cmake -S "$source_dir" -B "$build_dir" \
    -DCMAKE_BUILD_TYPE=Release \
    -DGGML_METAL=ON -DGGML_ACCELERATE=ON \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF \
    -DLLAMA_USE_PREBUILT_UI=OFF \
    -DLLAMA_BUILD_NUMBER=11201 \
    -DLLAMA_BUILD_COMMIT=2145525a4081d66ff1a87cf43ef809f95a85ac0c
cmake --build "$build_dir" --target llama-cli llama-server -j2

c++ -std=c++17 -O2 -I "$source_dir/ggml/include" \
    "$series/ggml_smoke.cpp" \
    -L "$build_dir/bin" -lggml-cpu -lggml-base \
    -Wl,-rpath,"$build_dir/bin" -o "$build_dir/ggml-smoke"
"$build_dir/ggml-smoke"

"$build_dir/bin/llama-cli" --version
