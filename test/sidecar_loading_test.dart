import 'dart:io';

import 'package:test/test.dart';

import '_fixtures.dart';
import 'package:dart_vector_embedding/src/native_bindings.dart';

void main() {
  test('sidecar resolution ignores the working directory', () async {
    final sidecar = File(builtSidecarLibraryPath());
    expect(
      sidecar.existsSync(),
      isTrue,
      reason: 'Expected the hook-built sidecar at ${sidecar.path}',
    );

    final temporaryDirectory = await Directory.systemTemp.createTemp(
      'dart_vector_embedding_sidecar_',
    );
    final copiedSidecar = File(
      '${temporaryDirectory.path}${Platform.pathSeparator}${sidecar.uri.pathSegments.last}',
    );
    await sidecar.copy(copiedSidecar.path);

    try {
      final originalDirectory = Directory.current;
      Directory.current = temporaryDirectory;
      try {
        expect(
          VeNativeBindings.sidecarLibraryPath(),
          isNot(copiedSidecar.absolute.path),
        );
      } finally {
        Directory.current = originalDirectory;
      }
    } finally {
      await temporaryDirectory.delete(recursive: true);
    }
  });
}
