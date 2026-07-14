## 0.1.1

- Include the vendored llama.cpp `src/models` sources required by the native
  CMake build; local GGUF test models remain excluded from the package.

## 0.1.0

- Cross-platform Dart Native embedding package backed by vendored `llama.cpp` sources.
- Shared native `llama_model + llama_context` per model path within one process.
- Async-only Dart API for `open`, `embed`, `embedBatch`, and `close`.
- Native worker-thread request queue with callback-based async completion for safe multi-isolate access.
- GPU offload enabled when the host/backend supports it.
- Bounded per-model request queues with `VeQueueFullException` backpressure.
- Safe last-handle shutdown while native work is still queued.
- Auto-detected CUDA and Vulkan backends with CPU fallback.
- Portable CPU builds with bounded text and batch request sizes.
- Reentrant native callback shutdown protection and full-context micro-batching.
- Embedding latency benchmark and documented test-model setup.
