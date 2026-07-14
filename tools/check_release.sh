#!/usr/bin/env bash
# Run the publish checks locally. Model-dependent tests run only when a test
# model is available locally; this script never downloads model data.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DEFAULT_MODEL="$REPO_ROOT/models/embeddinggemma-300M-qat-Q4_0.gguf"
MODEL_PATH="${DART_VECTOR_EMBEDDING_TEST_MODEL:-$DEFAULT_MODEL}"

cd "$REPO_ROOT"
dart format --output=none --set-exit-if-changed .
dart analyze

if [ -f "$MODEL_PATH" ]; then
  DART_VECTOR_EMBEDDING_TEST_MODEL="$MODEL_PATH" dart test
  DART_VECTOR_EMBEDDING_TEST_MODEL="$MODEL_PATH" bash test/run_native_regression.sh
else
  echo "Skipping model-dependent tests: no model at $MODEL_PATH" >&2
  echo "Set DART_VECTOR_EMBEDDING_TEST_MODEL to run them." >&2
fi

dart pub publish --dry-run
