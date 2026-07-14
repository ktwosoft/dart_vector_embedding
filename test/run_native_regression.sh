#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="$REPO_ROOT/.dart_tool/native_regression"
LIB_DIR="$BUILD_DIR/lib"
MODEL_PATH="${1:-${DART_VECTOR_EMBEDDING_TEST_MODEL:-$REPO_ROOT/models/embeddinggemma-300M-qat-Q4_0.gguf}}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "Test model not found: $MODEL_PATH" >&2
  echo "See the Running Tests section in README.md." >&2
  exit 66
fi

cmake \
  -S "$REPO_ROOT/native" \
  -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DDVE_OUTPUT_DIR="$LIB_DIR" \
  -DDVE_BUILD_TESTS=ON \
  -DDVE_ENABLE_METAL=OFF \
  -DDVE_ENABLE_CUDA=OFF \
  -DDVE_ENABLE_VULKAN=OFF

cmake --build \
  "$BUILD_DIR" \
  --config Release \
  --target dve_reentrant_close_test \
  --parallel

TEST_EXECUTABLE="$BUILD_DIR/dve_reentrant_close_test"
if [ -x "$BUILD_DIR/Release/dve_reentrant_close_test.exe" ]; then
  TEST_EXECUTABLE="$BUILD_DIR/Release/dve_reentrant_close_test.exe"
elif [ -x "$BUILD_DIR/dve_reentrant_close_test.exe" ]; then
  TEST_EXECUTABLE="$BUILD_DIR/dve_reentrant_close_test.exe"
fi

"$TEST_EXECUTABLE" "$MODEL_PATH"
