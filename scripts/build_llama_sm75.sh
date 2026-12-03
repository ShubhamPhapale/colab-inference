#!/usr/bin/env bash
# Build llama-server with CUDA for the T4 (sm_75) and package it as a release asset.
# Official llama.cpp CUDA binaries don't include sm_75, so this is needed once per llama.cpp version.
# Usage (on a Colab T4):  bash scripts/build_llama_sm75.sh b12966
# Then upload:            gh release create llama-b12966-sm75 llama-server-b12966-cuda-sm75.tar.gz -R ShubhamPhapale/colab-inference
set -euo pipefail
TAG="${1:-b12966}"
WORK="${WORK:-/content/llm/src-$TAG}"
[ -d "$WORK" ] || git clone -q --depth 1 --branch "$TAG" https://github.com/ggml-org/llama.cpp "$WORK"
cmake -S "$WORK" -B "$WORK/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 \
  -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
  -DGGML_NATIVE=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build "$WORK/build" -j"$(( $(nproc) + 1 ))" --target llama-server llama-bench
tar czf "llama-server-$TAG-cuda-sm75.tar.gz" -C "$WORK/build/bin" llama-server llama-bench
echo "built llama-server-$TAG-cuda-sm75.tar.gz"
