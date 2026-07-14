#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# update_llama_cpp_subset.sh — Refresh the vendored llama.cpp subset
#
# Usage:
#   ./tools/update_llama_cpp_subset.sh <new-commit-sha>
#
# This script updates the vendored llama.cpp subset under third_party/llama.cpp/
# to the specified upstream commit. It copies only the files needed for the
# dart_vector_embedding native library build.
# ---------------------------------------------------------------------------

set -euo pipefail

if [ $# -ne 1 ]; then
  echo "Usage: $0 <new-commit-sha>" >&2
  exit 1
fi

NEW_COMMIT="$1"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
THIRD_PARTY_DIR="$REPO_ROOT/third_party/llama.cpp"
UPSTREAM_URL="${LLAMA_CPP_UPSTREAM_URL:-https://github.com/ggml-org/llama.cpp}"
TEMP_DIR="$(mktemp -d)"

PINNED_LINE_COUNT="$(grep -c '^- \*\*Pinned Commit\*\*:' "$THIRD_PARTY_DIR/UPSTREAM.md" || true)"
if [ "$PINNED_LINE_COUNT" -ne 1 ]; then
  echo "Expected exactly one pinned commit field in $THIRD_PARTY_DIR/UPSTREAM.md" >&2
  exit 1
fi

cleanup() {
  rm -rf "$TEMP_DIR"
}
trap cleanup EXIT

echo "Fetching upstream commit $NEW_COMMIT..."
cd "$TEMP_DIR"
git clone --depth 1 --branch main "$UPSTREAM_URL" llama.cpp_src 2>/dev/null || \
  git clone --depth 1 "$UPSTREAM_URL" llama.cpp_src
cd llama.cpp_src
git fetch --depth 1 origin "$NEW_COMMIT"
git checkout "$NEW_COMMIT"
RESOLVED_COMMIT="$(git rev-parse HEAD)"

echo "Copying vendored subset..."

# License
cp LICENSE "$THIRD_PARTY_DIR/LICENSE"

# Headers
cp include/llama.h "$THIRD_PARTY_DIR/include/"
cp include/llama-cpp.h "$THIRD_PARTY_DIR/include/"

# llama.cpp sources
for f in src/*.cpp src/*.h; do
  [ -f "$f" ] && cp "$f" "$THIRD_PARTY_DIR/src/"
done
if [ -d src/models ]; then
  cp -r src/models "$THIRD_PARTY_DIR/src/"
fi

# ggml headers
for h in ggml/include/ggml.h ggml/include/ggml-alloc.h ggml/include/ggml-backend.h \
         ggml/include/ggml-cpp.h ggml/include/ggml-cpu.h ggml/include/ggml-opt.h \
         ggml/include/ggml-vulkan.h ggml/include/gguf.h; do
  [ -f "$h" ] && cp "$h" "$THIRD_PARTY_DIR/ggml/include/"
done

# ggml core sources
for f in ggml/src/ggml.c ggml/src/ggml.cpp ggml/src/ggml-alloc.c \
         ggml/src/ggml-backend.cpp ggml/src/ggml-backend-impl.h \
         ggml/src/ggml-backend-reg.cpp ggml/src/ggml-backend-meta.cpp \
         ggml/src/ggml-impl.h ggml/src/ggml-common.h \
         ggml/src/ggml-quants.c ggml/src/ggml-quants.h \
         ggml/src/ggml-threading.cpp ggml/src/ggml-threading.h \
         ggml/src/gguf.cpp ggml/src/ggml-opt.cpp; do
  [ -f "$f" ] && cp "$f" "$THIRD_PARTY_DIR/ggml/src/"
done

# ggml-cpu backend
for f in ggml/src/ggml-cpu/*.c ggml/src/ggml-cpu/*.cpp ggml/src/ggml-cpu/*.h; do
  [ -f "$f" ] && cp "$f" "$THIRD_PARTY_DIR/ggml/src/ggml-cpu/"
done

# ggml-cuda backend
if [ -d ggml/src/ggml-cuda ]; then
  for f in ggml/src/ggml-cuda/*.cu ggml/src/ggml-cuda/*.cuh; do
    [ -f "$f" ] && cp "$f" "$THIRD_PARTY_DIR/ggml/src/ggml-cuda/"
  done
  [ -f ggml/src/ggml-cuda/CMakeLists.txt ] && cp ggml/src/ggml-cuda/CMakeLists.txt "$THIRD_PARTY_DIR/ggml/src/ggml-cuda/"
  [ -f ggml/src/ggml-cuda/template-instances ] && cp ggml/src/ggml-cuda/template-instances "$THIRD_PARTY_DIR/ggml/src/ggml-cuda/"
fi

# ggml-vulkan backend
if [ -d ggml/src/ggml-vulkan ]; then
  mkdir -p "$THIRD_PARTY_DIR/ggml/src/ggml-vulkan"
  cp -R ggml/src/ggml-vulkan/. "$THIRD_PARTY_DIR/ggml/src/ggml-vulkan/"
fi

# ggml-metal backend
if [ -d ggml/src/ggml-metal ]; then
  for f in ggml/src/ggml-metal/*.cpp ggml/src/ggml-metal/*.m ggml/src/ggml-metal/*.h \
           ggml/src/ggml-metal/*.metal; do
    [ -f "$f" ] && cp "$f" "$THIRD_PARTY_DIR/ggml/src/ggml-metal/"
  done
  [ -f ggml/src/ggml-metal/CMakeLists.txt ] && cp ggml/src/ggml-metal/CMakeLists.txt "$THIRD_PARTY_DIR/ggml/src/ggml-metal/"
fi

# CMake modules
if [ -d cmake ]; then
  cp -r cmake/* "$THIRD_PARTY_DIR/cmake/" 2>/dev/null || true
fi
if [ -d ggml/cmake ]; then
  cp -r ggml/cmake/* "$THIRD_PARTY_DIR/ggml/cmake/" 2>/dev/null || true
fi

# Update UPSTREAM.md. Write a new file instead of using sed -i, whose syntax
# differs between BSD/macOS and GNU/Linux.
UPDATED_UPSTREAM="$TEMP_DIR/UPSTREAM.md"
awk -v commit="$RESOLVED_COMMIT" '
  /^- \*\*Pinned Commit\*\*:/ {
    print "- **Pinned Commit**: `" commit "`"
    next
  }
  { print }
' "$THIRD_PARTY_DIR/UPSTREAM.md" > "$UPDATED_UPSTREAM"
mv "$UPDATED_UPSTREAM" "$THIRD_PARTY_DIR/UPSTREAM.md"

echo "Done! Vendored subset updated to commit $RESOLVED_COMMIT."
echo "Please verify with: git diff --stat third_party/llama.cpp/"
