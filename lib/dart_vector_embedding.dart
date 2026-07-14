/// Cross-platform Dart Native GGUF embeddings through vendored llama.cpp.
///
/// Exposes an async API over a shared native runtime. Same-path opens in a
/// process reuse one native model/context, while queued requests are executed
/// on a dedicated native worker thread for that shared model slot.
library;

export 'src/embedder.dart'
    show
        Embedder,
        PoolingType,
        VeException,
        VeInvalidArgumentException,
        VeConfigMismatchException,
        VeQueueFullException,
        VeLoadException,
        VeNativeException;
