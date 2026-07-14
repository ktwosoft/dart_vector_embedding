import 'dart:io';

import 'package:test/test.dart';

import '_fixtures.dart';

void main() {
  test(
    'closing the last native handle with queued work does not crash',
    () async {
      final result = await Process.run(
        Platform.resolvedExecutable,
        ['run', 'test/early_close_probe.dart', testModelPath],
        workingDirectory: projectRoot,
        environment: {
          ...Platform.environment,
          'DART_VECTOR_EMBEDDING_FORCE_DYNAMIC_LIBRARY': 'true',
          'DART_VECTOR_EMBEDDING_LIBRARY_PATH': builtSidecarLibraryPath(),
        },
      );

      expect(
        result.exitCode,
        equals(0),
        reason: 'stdout:\n${result.stdout}\nstderr:\n${result.stderr}',
      );
    },
    timeout: const Timeout(Duration(minutes: 3)),
  );
}
