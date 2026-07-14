#!/usr/bin/env bash
# Keep this wrapper for contributors who prefer a shell entry point. The same
# serial execution policy is also configured in dart_test.yaml for `dart test`.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
MODEL_PATH="${DART_VECTOR_EMBEDDING_TEST_MODEL:-$REPO_ROOT/models/embeddinggemma-300M-qat-Q4_0.gguf}"

if [ ! -f "$MODEL_PATH" ]; then
  echo "Test model not found: $MODEL_PATH" >&2
  echo "See the Running Tests section in README.md." >&2
  exit 66
fi

cd "$REPO_ROOT"
dart test "$@"
