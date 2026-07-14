import 'dart:async';
import 'dart:ffi';
import 'dart:io';

import 'package:dart_vector_embedding/src/native_bindings.dart';
import 'package:ffi/ffi.dart';

typedef _EmbeddingCallback = Void Function(Int32, IntPtr, Int32);

Future<void> main(List<String> args) async {
  if (args.length != 1) {
    stderr.writeln('usage: early_close_probe.dart <model-path>');
    exitCode = 64;
    return;
  }

  final native = VeNativeBindings();
  final modelPath = args.single.toNativeUtf8();
  final errorCode = calloc<Int32>();
  final handle = native.veOpen(modelPath, 256, 2048, 0, 1, 1, errorCode);
  calloc.free(modelPath);

  if (handle.address == 0 || errorCode.value != 0) {
    stderr.writeln('open failed: ${errorCode.value}');
    calloc.free(errorCode);
    exitCode = 1;
    return;
  }
  calloc.free(errorCode);

  final completed = Completer<void>();
  late final NativeCallable<_EmbeddingCallback> callback;
  callback = NativeCallable<_EmbeddingCallback>.listener((
    int code,
    int dataAddress,
    int floatCount,
  ) {
    if (dataAddress != 0) {
      native.veFree(Pointer<Void>.fromAddress(dataAddress));
    }
    if (!completed.isCompleted) {
      if (code == 0 && floatCount == 256) {
        completed.complete();
      } else {
        completed.completeError(
          StateError('embedding failed: code=$code floats=$floatCount'),
        );
      }
    }
  });

  final text = ('worker lifetime regression ' * 128).toNativeUtf8();
  final scheduleCode = native.veEmbedAsync(
    handle,
    text,
    callback.nativeFunction,
  );
  calloc.free(text);
  if (scheduleCode != 0) {
    callback.close();
    stderr.writeln('schedule failed: $scheduleCode');
    exitCode = 1;
    return;
  }

  final closeCode = native.veClose(handle);
  if (closeCode != 0) {
    callback.close();
    stderr.writeln('close failed: $closeCode');
    exitCode = 1;
    return;
  }

  await completed.future.timeout(const Duration(seconds: 30));
  await Future<void>.delayed(const Duration(milliseconds: 100));
  callback.close();
}
