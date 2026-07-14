import 'dart:async';
import 'dart:convert';
import 'dart:ffi';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

import 'native_bindings.dart';

// Each Dart isolate resolves the package-managed native asset once. The native
// registry, model, and worker remain shared at the process level in C++.
final VeNativeBindings _nativeBindings = VeNativeBindings();

typedef _NativeOpenCallbackSig = Void Function(Int32, IntPtr, Int32);
typedef _NativeStatusCallbackSig = Void Function(Int32);
typedef _NativeEmbeddingCallbackSig = Void Function(Int32, IntPtr, Int32);

enum _VeErrorCode {
  ok(0),
  nullArg(-1),
  invalidArg(-2),
  configMismatch(-3),
  queueFull(-4),
  loadFailed(-5),
  native(-10);

  final int code;
  const _VeErrorCode(this.code);

  static _VeErrorCode fromCode(int code) => values.firstWhere(
    (value) => value.code == code,
    orElse: () => _VeErrorCode.native,
  );
}

class VeException implements Exception {
  final String message;
  const VeException(this.message);

  @override
  String toString() => 'VeException: $message';
}

class VeInvalidArgumentException extends VeException {
  const VeInvalidArgumentException(super.message);
}

class VeConfigMismatchException extends VeException {
  const VeConfigMismatchException(super.message);
}

class VeQueueFullException extends VeException {
  const VeQueueFullException(super.message);
}

class VeLoadException extends VeException {
  const VeLoadException(super.message);
}

class VeNativeException extends VeException {
  const VeNativeException(super.message);
}

/// Owns one listener callback until its native request finishes.
final class _NativeRequest<T> {
  final Completer<T> _completer;
  Object? _callback;
  bool _finished = false;

  _NativeRequest([Completer<T>? completer])
    : _completer = completer ?? Completer<T>();

  Future<T> get future => _completer.future;

  void retain<TCallback extends Function>(NativeCallable<TCallback> callback) {
    _callback = callback;
  }

  void succeed<TCallback extends Function>(
    NativeCallable<TCallback> callback,
    T value,
  ) => _finish(callback, () => _completer.complete(value));

  void fail<TCallback extends Function>(
    NativeCallable<TCallback> callback,
    Object error,
  ) => _finish(callback, () => _completer.completeError(error));

  void _finish<TCallback extends Function>(
    NativeCallable<TCallback> callback,
    void Function() complete,
  ) {
    if (_finished || !identical(_callback, callback)) return;
    _finished = true;
    callback.close();
    _callback = null;
    scheduleMicrotask(complete);
  }
}

/// Pooling strategy for the embedding model.
enum PoolingType {
  mean(1),
  cls(2),
  last(3);

  final int nativeValue;
  const PoolingType(this.nativeValue);
}

/// An async handle to a shared GGUF embedding runtime loaded via llama.cpp.
///
/// Same-path opens in a process share one native `llama_model + llama_context`.
/// Requests are executed on a native worker thread per shared model slot, so
/// callers from multiple isolates can await embeddings without helper isolates.
class Embedder {
  static const int _maxTextBytes = 1024 * 1024;
  static const int _maxBatchSize = 256;
  static const int _maxBatchTextBytes = 4 * 1024 * 1024;

  final VeNativeBindings _native;
  final int _handleAddress;
  final int _outDim;

  bool _closing = false;
  bool _closed = false;
  int _pendingOperations = 0;
  Completer<void>? _closeCompleter;

  Embedder._({
    required this._native,
    required this._handleAddress,
    required this._outDim,
  });

  /// Opens (or attaches to) a GGUF embedding model at [modelPath].
  ///
  /// [modelPath] must not contain a NUL character.
  ///
  /// Same-path opens attach to one shared native runtime. To reuse that shared
  /// runtime, [outDim], [nCtx], [pooling], and [normalize] must match the
  /// existing slot's effective configuration. [nThreads] is first-opener-wins.
  static Future<Embedder> open({
    required String modelPath,
    int outDim = 256,
    int nCtx = 2048,
    int nThreads = 0,
    PoolingType pooling = PoolingType.mean,
    bool normalize = true,
  }) async {
    final pathError = _validateNoNul(modelPath, 'Model path');
    if (pathError != null) throw pathError;

    final modelPathPtr = modelPath.toNativeUtf8();
    final request = _NativeRequest<Embedder>();

    late final NativeCallable<_NativeOpenCallbackSig> callback;
    callback = NativeCallable<_NativeOpenCallbackSig>.listener((
      int code,
      int handleAddress,
      int resolvedOutDim,
    ) {
      final error = _VeErrorCode.fromCode(code);
      if (error != _VeErrorCode.ok) {
        request.fail(callback, _errorForCode(error, modelPath));
      } else if (handleAddress == 0) {
        request.fail(
          callback,
          const VeNativeException('Native error: open returned a null handle'),
        );
      } else {
        request.succeed(
          callback,
          Embedder._(
            native: _nativeBindings,
            handleAddress: handleAddress,
            outDim: resolvedOutDim,
          ),
        );
      }
    });
    request.retain(callback);

    final scheduleCode = _VeErrorCode.fromCode(
      _nativeBindings.veOpenAsync(
        modelPathPtr,
        outDim,
        nCtx,
        nThreads,
        pooling.nativeValue,
        normalize ? 1 : 0,
        callback.nativeFunction,
      ),
    );
    calloc.free(modelPathPtr);

    if (scheduleCode != _VeErrorCode.ok) {
      request.fail(callback, _errorForCode(scheduleCode, modelPath));
    }
    return request.future;
  }

  /// Embeds [text] and returns a vector of length [outDim]. [text] must not
  /// contain a NUL character.
  ///
  /// Same-model requests execute in FIFO order on one native worker thread.
  /// The caller isolate remains free while the request is waiting or running.
  Future<Float32List> embed(String text) {
    final inputError = _validateText(text, 'Embedding input');
    if (inputError != null) return Future.error(inputError);

    return _runOperation(() {
      final request = _NativeRequest<Float32List>();
      final textPtr = text.toNativeUtf8();

      late final NativeCallable<_NativeEmbeddingCallbackSig> callback;
      callback = NativeCallable<_NativeEmbeddingCallbackSig>.listener((
        int code,
        int dataAddress,
        int floatCount,
      ) {
        final error = _VeErrorCode.fromCode(code);
        if (error != _VeErrorCode.ok) {
          request.fail(callback, _errorForCode(error, 'embedding input'));
        } else if (dataAddress == 0) {
          request.fail(
            callback,
            const VeNativeException('Native error: embedding result was null'),
          );
        } else if (floatCount != _outDim) {
          _freeNativeAddress(dataAddress);
          request.fail(
            callback,
            VeNativeException(
              'Native error: expected $_outDim floats, got $floatCount',
            ),
          );
        } else {
          request.succeed(
            callback,
            _copyNativeFloatBuffer(dataAddress, floatCount),
          );
        }
      });
      request.retain(callback);

      final scheduleCode = _VeErrorCode.fromCode(
        _native.veEmbedAsync(_handle, textPtr, callback.nativeFunction),
      );
      calloc.free(textPtr);
      if (scheduleCode != _VeErrorCode.ok) {
        request.fail(callback, _errorForCode(scheduleCode, 'embedding input'));
      }
      return request.future;
    });
  }

  /// Embeds multiple NUL-free texts in one queued native request.
  Future<List<Float32List>> embedBatch(List<String> texts) {
    if (texts.isEmpty) return Future.value(const <Float32List>[]);
    if (texts.length > _maxBatchSize) {
      return Future.error(
        const VeInvalidArgumentException(
          'Embedding batches may contain at most 256 items',
        ),
      );
    }

    var totalTextBytes = 0;
    for (final text in texts) {
      final inputError = _validateText(text, 'Embedding batch item');
      if (inputError != null) return Future.error(inputError);

      final bytes = utf8.encode(text).length;
      if (bytes > _maxBatchTextBytes - totalTextBytes) {
        return Future.error(
          const VeInvalidArgumentException(
            'Embedding batch text exceeds the native request limits',
          ),
        );
      }
      totalTextBytes += bytes;
    }

    return _runOperation(() {
      final request = _NativeRequest<List<Float32List>>();
      final textPtrs = calloc<Pointer<Utf8>>(texts.length);
      final textAllocs = <Pointer<Utf8>>[];
      for (var i = 0; i < texts.length; i++) {
        final pointer = texts[i].toNativeUtf8();
        textPtrs[i] = pointer;
        textAllocs.add(pointer);
      }

      late final NativeCallable<_NativeEmbeddingCallbackSig> callback;
      callback = NativeCallable<_NativeEmbeddingCallbackSig>.listener((
        int code,
        int dataAddress,
        int floatCount,
      ) {
        final error = _VeErrorCode.fromCode(code);
        if (error != _VeErrorCode.ok) {
          request.fail(callback, _errorForCode(error, 'embedding batch'));
          return;
        }
        if (dataAddress == 0) {
          request.fail(
            callback,
            const VeNativeException(
              'Native error: batch embedding result was null',
            ),
          );
          return;
        }

        final expectedFloatCount = texts.length * _outDim;
        if (floatCount != expectedFloatCount) {
          _freeNativeAddress(dataAddress);
          request.fail(
            callback,
            VeNativeException(
              'Native error: expected $expectedFloatCount floats, got $floatCount',
            ),
          );
          return;
        }

        final flat = _copyNativeFloatBuffer(dataAddress, floatCount);
        final results = <Float32List>[];
        for (var i = 0; i < texts.length; i++) {
          final start = i * _outDim;
          results.add(Float32List.sublistView(flat, start, start + _outDim));
        }
        request.succeed(callback, results);
      });
      request.retain(callback);

      final scheduleCode = _VeErrorCode.fromCode(
        _native.veEmbedBatchAsync(
          _handle,
          textPtrs,
          texts.length,
          callback.nativeFunction,
        ),
      );
      for (final pointer in textAllocs) {
        calloc.free(pointer);
      }
      calloc.free(textPtrs);

      if (scheduleCode != _VeErrorCode.ok) {
        request.fail(callback, _errorForCode(scheduleCode, 'embedding batch'));
      }
      return request.future;
    });
  }

  /// Effective output dimension for vectors returned by this embedder.
  int get outDim => _outDim;

  /// Releases this handle after its in-flight requests complete.
  Future<void> close() {
    if (_closed) return Future.value();
    if (_closeCompleter != null) return _closeCompleter!.future;

    _closing = true;
    _closeCompleter = Completer<void>();
    if (_pendingOperations == 0) unawaited(_finishClose());
    return _closeCompleter!.future;
  }

  Future<T> _runOperation<T>(Future<T> Function() operation) async {
    _ensureOpen();
    _pendingOperations++;
    try {
      return await operation();
    } finally {
      _pendingOperations--;
      if (_closing && _pendingOperations == 0) unawaited(_finishClose());
    }
  }

  Future<void> _finishClose() async {
    if (_closed) {
      if (!(_closeCompleter?.isCompleted ?? true)) _closeCompleter!.complete();
      return;
    }

    final request = _NativeRequest<void>(_closeCompleter!);
    late final NativeCallable<_NativeStatusCallbackSig> callback;
    callback = NativeCallable<_NativeStatusCallbackSig>.listener((int code) {
      final error = _VeErrorCode.fromCode(code);
      if (error == _VeErrorCode.ok) {
        _closed = true;
        request.succeed(callback, null);
      } else {
        request.fail(callback, _errorForCode(error, 'close'));
      }
    });
    request.retain(callback);

    final scheduleCode = _VeErrorCode.fromCode(
      _native.veCloseAsync(_handle, callback.nativeFunction),
    );
    if (scheduleCode != _VeErrorCode.ok) {
      request.fail(callback, _errorForCode(scheduleCode, 'close'));
    }
  }

  void _ensureOpen() {
    if (_closed) throw const VeNativeException('Embedder is already closed');
    if (_closing) throw const VeNativeException('Embedder is closing');
  }

  Pointer<Void> get _handle => Pointer<Void>.fromAddress(_handleAddress);

  Float32List _copyNativeFloatBuffer(int dataAddress, int floatCount) {
    final pointer = Pointer<Float>.fromAddress(dataAddress);
    final result = Float32List(floatCount);
    try {
      for (var i = 0; i < floatCount; i++) {
        result[i] = pointer[i];
      }
      return result;
    } finally {
      _native.veFree(pointer.cast());
    }
  }

  void _freeNativeAddress(int dataAddress) {
    _native.veFree(Pointer<Void>.fromAddress(dataAddress));
  }

  static VeException _errorForCode(_VeErrorCode code, String detail) {
    switch (code) {
      case _VeErrorCode.ok:
        return VeNativeException('Unexpected success state: $detail');
      case _VeErrorCode.nullArg:
      case _VeErrorCode.invalidArg:
        return VeInvalidArgumentException('Invalid argument: $detail');
      case _VeErrorCode.configMismatch:
        return VeConfigMismatchException(
          'Config mismatch for shared model: $detail',
        );
      case _VeErrorCode.queueFull:
        return VeQueueFullException('Native request queue is full: $detail');
      case _VeErrorCode.loadFailed:
        return VeLoadException('Failed to load model: $detail');
      case _VeErrorCode.native:
        return VeNativeException('Native error: $detail');
    }
  }

  static VeInvalidArgumentException? _validateText(
    String text,
    String description,
  ) {
    final nulError = _validateNoNul(text, description);
    if (nulError != null) return nulError;
    if (utf8.encode(text).length <= _maxTextBytes) return null;
    return VeInvalidArgumentException(
      '$description exceeds the 1 MiB UTF-8 limit',
    );
  }

  static VeInvalidArgumentException? _validateNoNul(
    String value,
    String description,
  ) {
    if (!value.contains('\u0000')) return null;
    return VeInvalidArgumentException(
      '$description must not contain a NUL character',
    );
  }
}
