@ffi.DefaultAsset('package:dart_vector_embedding/src/native_bindings.dart')
library;

import 'dart:ffi' as ffi;
import 'dart:io';

import 'package:ffi/ffi.dart';

typedef VeHandle = ffi.Pointer<ffi.Void>;

const _veAbiVersion = 2;
const _libraryPathEnvVar = 'DART_VECTOR_EMBEDDING_LIBRARY_PATH';
const _forceDynamicLibraryEnvVar =
    'DART_VECTOR_EMBEDDING_FORCE_DYNAMIC_LIBRARY';

typedef _NativeVeAbiVersion = ffi.Int32 Function();
typedef _DartVeAbiVersion = int Function();
typedef _NativeVeFree = ffi.Void Function(ffi.Pointer<ffi.Void>);
typedef _DartVeFree = void Function(ffi.Pointer<ffi.Void>);

typedef _NativeVeOpen =
    VeHandle Function(
      ffi.Pointer<Utf8>,
      ffi.Int32,
      ffi.Int32,
      ffi.Int32,
      ffi.Int32,
      ffi.Int32,
      ffi.Pointer<ffi.Int32>,
    );
typedef _DartVeOpen =
    VeHandle Function(
      ffi.Pointer<Utf8>,
      int,
      int,
      int,
      int,
      int,
      ffi.Pointer<ffi.Int32>,
    );
typedef _NativeVeClose = ffi.Int32 Function(VeHandle);
typedef _DartVeClose = int Function(VeHandle);

typedef VeAsyncOpenCallback =
    ffi.Void Function(ffi.Int32, ffi.IntPtr, ffi.Int32);
typedef VeAsyncStatusCallback = ffi.Void Function(ffi.Int32);
typedef VeAsyncEmbeddingCallback =
    ffi.Void Function(ffi.Int32, ffi.IntPtr, ffi.Int32);

typedef _NativeVeOpenAsync =
    ffi.Int32 Function(
      ffi.Pointer<Utf8>,
      ffi.Int32,
      ffi.Int32,
      ffi.Int32,
      ffi.Int32,
      ffi.Int32,
      ffi.Pointer<ffi.NativeFunction<VeAsyncOpenCallback>>,
    );
typedef _DartVeOpenAsync =
    int Function(
      ffi.Pointer<Utf8>,
      int,
      int,
      int,
      int,
      int,
      ffi.Pointer<ffi.NativeFunction<VeAsyncOpenCallback>>,
    );
typedef _NativeVeCloseAsync =
    ffi.Int32 Function(
      VeHandle,
      ffi.Pointer<ffi.NativeFunction<VeAsyncStatusCallback>>,
    );
typedef _DartVeCloseAsync =
    int Function(
      VeHandle,
      ffi.Pointer<ffi.NativeFunction<VeAsyncStatusCallback>>,
    );

typedef _NativeVeEmbedAsync =
    ffi.Int32 Function(
      VeHandle,
      ffi.Pointer<Utf8>,
      ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>>,
    );
typedef _DartVeEmbedAsync =
    int Function(
      VeHandle,
      ffi.Pointer<Utf8>,
      ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>>,
    );
typedef _NativeVeEmbedBatchAsync =
    ffi.Int32 Function(
      VeHandle,
      ffi.Pointer<ffi.Pointer<Utf8>>,
      ffi.Int32,
      ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>>,
    );
typedef _DartVeEmbedBatchAsync =
    int Function(
      VeHandle,
      ffi.Pointer<ffi.Pointer<Utf8>>,
      int,
      ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>>,
    );

@ffi.Native<_NativeVeAbiVersion>(symbol: 've_abi_version')
external int nativeVeAbiVersion();

@ffi.Native<_NativeVeFree>(symbol: 've_free')
external void nativeVeFree(ffi.Pointer<ffi.Void> ptr);

@ffi.Native<_NativeVeOpen>(symbol: 've_open')
external VeHandle nativeVeOpen(
  ffi.Pointer<Utf8> modelPath,
  int outDim,
  int nCtx,
  int nThreads,
  int poolingType,
  int normalize,
  ffi.Pointer<ffi.Int32> errorCode,
);

@ffi.Native<_NativeVeClose>(symbol: 've_close')
external int nativeVeClose(VeHandle handle);

@ffi.Native<_NativeVeOpenAsync>(symbol: 've_open_async')
external int nativeVeOpenAsync(
  ffi.Pointer<Utf8> modelPath,
  int outDim,
  int nCtx,
  int nThreads,
  int poolingType,
  int normalize,
  ffi.Pointer<ffi.NativeFunction<VeAsyncOpenCallback>> callback,
);

@ffi.Native<_NativeVeCloseAsync>(symbol: 've_close_async')
external int nativeVeCloseAsync(
  VeHandle handle,
  ffi.Pointer<ffi.NativeFunction<VeAsyncStatusCallback>> callback,
);

@ffi.Native<_NativeVeEmbedAsync>(symbol: 've_embed_async')
external int nativeVeEmbedAsync(
  VeHandle handle,
  ffi.Pointer<Utf8> text,
  ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>> callback,
);

@ffi.Native<_NativeVeEmbedBatchAsync>(symbol: 've_embed_batch_async')
external int nativeVeEmbedBatchAsync(
  VeHandle handle,
  ffi.Pointer<ffi.Pointer<Utf8>> texts,
  int count,
  ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>> callback,
);

class VeNativeBindings {
  final _DartVeFree _veFree;
  final _DartVeOpen _veOpen;
  final _DartVeClose _veClose;
  final _DartVeOpenAsync _veOpenAsync;
  final _DartVeCloseAsync _veCloseAsync;
  final _DartVeEmbedAsync _veEmbedAsync;
  final _DartVeEmbedBatchAsync _veEmbedBatchAsync;

  factory VeNativeBindings() {
    final resolved = _ResolvedBindings.resolve();
    return VeNativeBindings._resolved(resolved);
  }

  VeNativeBindings._resolved(_ResolvedBindings resolved)
    : _veFree = resolved.veFree,
      _veOpen = resolved.veOpen,
      _veClose = resolved.veClose,
      _veOpenAsync = resolved.veOpenAsync,
      _veCloseAsync = resolved.veCloseAsync,
      _veEmbedAsync = resolved.veEmbedAsync,
      _veEmbedBatchAsync = resolved.veEmbedBatchAsync;

  static String libraryFileNameForCurrentPlatform() {
    if (Platform.isMacOS) return 'libdart_vector_embedding.dylib';
    if (Platform.isLinux) return 'libdart_vector_embedding.so';
    if (Platform.isWindows) return 'dart_vector_embedding.dll';
    throw UnsupportedError(
      'dart_vector_embedding sidecar library is unsupported on ${Platform.operatingSystem}',
    );
  }

  static String? sidecarLibraryPath() {
    final envPath = Platform.environment[_libraryPathEnvVar];
    if (envPath != null && envPath.isNotEmpty) {
      return File(envPath).absolute.path;
    }

    final resolvedExecutable = Platform.resolvedExecutable;
    if (resolvedExecutable.isNotEmpty) {
      final candidate = File(
        '${File(resolvedExecutable).absolute.parent.path}'
        '${Platform.pathSeparator}${libraryFileNameForCurrentPlatform()}',
      );
      if (candidate.existsSync()) return candidate.absolute.path;
    }
    return null;
  }

  static bool get shouldForceDynamicLibrary {
    switch (Platform.environment[_forceDynamicLibraryEnvVar]?.toLowerCase()) {
      case '1':
      case 'true':
      case 'yes':
      case 'on':
        return true;
      default:
        return false;
    }
  }

  void veFree(ffi.Pointer<ffi.Void> ptr) => _veFree(ptr);

  VeHandle veOpen(
    ffi.Pointer<Utf8> modelPath,
    int outDim,
    int nCtx,
    int nThreads,
    int poolingType,
    int normalize,
    ffi.Pointer<ffi.Int32> errorCode,
  ) => _veOpen(
    modelPath,
    outDim,
    nCtx,
    nThreads,
    poolingType,
    normalize,
    errorCode,
  );

  int veClose(VeHandle handle) => _veClose(handle);

  int veOpenAsync(
    ffi.Pointer<Utf8> modelPath,
    int outDim,
    int nCtx,
    int nThreads,
    int poolingType,
    int normalize,
    ffi.Pointer<ffi.NativeFunction<VeAsyncOpenCallback>> callback,
  ) => _veOpenAsync(
    modelPath,
    outDim,
    nCtx,
    nThreads,
    poolingType,
    normalize,
    callback,
  );

  int veCloseAsync(
    VeHandle handle,
    ffi.Pointer<ffi.NativeFunction<VeAsyncStatusCallback>> callback,
  ) => _veCloseAsync(handle, callback);

  int veEmbedAsync(
    VeHandle handle,
    ffi.Pointer<Utf8> text,
    ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>> callback,
  ) => _veEmbedAsync(handle, text, callback);

  int veEmbedBatchAsync(
    VeHandle handle,
    ffi.Pointer<ffi.Pointer<Utf8>> texts,
    int count,
    ffi.Pointer<ffi.NativeFunction<VeAsyncEmbeddingCallback>> callback,
  ) => _veEmbedBatchAsync(handle, texts, count, callback);
}

class _ResolvedBindings {
  final _DartVeFree veFree;
  final _DartVeOpen veOpen;
  final _DartVeClose veClose;
  final _DartVeOpenAsync veOpenAsync;
  final _DartVeCloseAsync veCloseAsync;
  final _DartVeEmbedAsync veEmbedAsync;
  final _DartVeEmbedBatchAsync veEmbedBatchAsync;

  _ResolvedBindings({
    required this.veFree,
    required this.veOpen,
    required this.veClose,
    required this.veOpenAsync,
    required this.veCloseAsync,
    required this.veEmbedAsync,
    required this.veEmbedBatchAsync,
  });

  factory _ResolvedBindings.resolve() {
    if (VeNativeBindings.shouldForceDynamicLibrary) {
      return _ResolvedBindings._fromDynamicLibrary(
        VeNativeBindings.sidecarLibraryPath(),
      );
    }

    try {
      final abiVersion = nativeVeAbiVersion();
      if (abiVersion != _veAbiVersion) {
        throw StateError(
          'dart_vector_embedding native asset ABI mismatch: expected $_veAbiVersion, got $abiVersion',
        );
      }
      return _ResolvedBindings(
        veFree: nativeVeFree,
        veOpen: nativeVeOpen,
        veClose: nativeVeClose,
        veOpenAsync: nativeVeOpenAsync,
        veCloseAsync: nativeVeCloseAsync,
        veEmbedAsync: nativeVeEmbedAsync,
        veEmbedBatchAsync: nativeVeEmbedBatchAsync,
      );
    } catch (_) {
      return _ResolvedBindings._fromDynamicLibrary(
        VeNativeBindings.sidecarLibraryPath(),
      );
    }
  }

  factory _ResolvedBindings._fromDynamicLibrary(String? libraryPath) {
    if (libraryPath == null) {
      final fileName = VeNativeBindings.libraryFileNameForCurrentPlatform();
      throw StateError(
        'dart_vector_embedding could not resolve a native asset or sidecar library. '
        'For compiled executables, place $fileName next to the executable or set $_libraryPathEnvVar.',
      );
    }

    final file = File(libraryPath);
    if (!file.existsSync()) {
      throw StateError(
        'dart_vector_embedding sidecar library not found at ${file.absolute.path}. '
        'Set $_libraryPathEnvVar to the correct file path.',
      );
    }

    final library = ffi.DynamicLibrary.open(file.absolute.path);
    final abiVersion = library
        .lookupFunction<_NativeVeAbiVersion, _DartVeAbiVersion>(
          've_abi_version',
        )();
    if (abiVersion != _veAbiVersion) {
      throw StateError(
        'dart_vector_embedding sidecar ABI mismatch: expected $_veAbiVersion, got $abiVersion.',
      );
    }

    return _ResolvedBindings(
      veFree: library.lookupFunction<_NativeVeFree, _DartVeFree>('ve_free'),
      veOpen: library.lookupFunction<_NativeVeOpen, _DartVeOpen>('ve_open'),
      veClose: library.lookupFunction<_NativeVeClose, _DartVeClose>('ve_close'),
      veOpenAsync: library.lookupFunction<_NativeVeOpenAsync, _DartVeOpenAsync>(
        've_open_async',
      ),
      veCloseAsync: library
          .lookupFunction<_NativeVeCloseAsync, _DartVeCloseAsync>(
            've_close_async',
          ),
      veEmbedAsync: library
          .lookupFunction<_NativeVeEmbedAsync, _DartVeEmbedAsync>(
            've_embed_async',
          ),
      veEmbedBatchAsync: library
          .lookupFunction<_NativeVeEmbedBatchAsync, _DartVeEmbedBatchAsync>(
            've_embed_batch_async',
          ),
    );
  }
}
