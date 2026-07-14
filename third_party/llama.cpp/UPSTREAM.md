# Upstream: llama.cpp

- **Repository**: https://github.com/ggml-org/llama.cpp
- **Pinned Commit**: `0badc06ab53a8eb96e01242b92ec1365c4465a2a` (gguf-v0.19.0-913-g0badc06ab)
- **License**: MIT (see `LICENSE`)

## Vendored Subset

This directory contains a minimal vendored subset of the llama.cpp source tree,
sufficient to build the `dart_vector_embedding` native library with CPU, CUDA,
Vulkan, and Metal backends.

### Included

- `include/` — public llama.h and llama-cpp.h headers
- `src/` — llama.cpp library sources
- `ggml/` — ggml tensor library (core + CPU backend)
- `ggml/src/ggml-cpu/` — CPU backend implementation
- `ggml/src/ggml-cuda/` — CUDA GPU backend (NVIDIA)
- `ggml/src/ggml-vulkan/` — Vulkan GPU backend
- `ggml/src/ggml-metal/` — Metal GPU backend (Apple Silicon)
- `cmake/` — CMake helper modules
- `LICENSE` — MIT license

### Excluded

- CLI tools, server, examples, tests
- Other accelerator backends (SYCL, CANN, etc.)
- Python scripts, documentation, CI configuration
- Vendor directories not required for embedding

## Updating

To update the vendored subset to a newer upstream commit, run:

```sh
tools/update_llama_cpp_subset.sh <new-commit-sha>
```

This will:
1. Fetch the upstream commit
2. Copy only the approved files
3. Update this file with the new commit SHA
