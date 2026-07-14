import 'dart:io';
import 'dart:isolate';
import 'dart:math' as math;
import 'dart:typed_data';

import 'package:test/test.dart';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';
import 'package:dart_vector_embedding/src/native_bindings.dart';

String get projectRoot {
  final cwd = Directory.current.path;
  if (cwd.endsWith('/test')) {
    return Directory(cwd).parent.path;
  }
  return cwd;
}

String get testModelPath {
  final path =
      Platform.environment['DART_VECTOR_EMBEDDING_TEST_MODEL'] ??
      '$projectRoot/models/embeddinggemma-300M-qat-Q4_0.gguf';
  if (!File(path).existsSync()) {
    throw StateError(
      'Test model not found at $path. See the Running Tests section in README.md.',
    );
  }
  return path;
}

String builtSidecarLibraryPath() {
  final fileName = VeNativeBindings.libraryFileNameForCurrentPlatform();
  final hookOutput = Directory(
    '$projectRoot/.dart_tool/hooks_runner/shared/dart_vector_embedding',
  );
  final hookCandidates = hookOutput.existsSync()
      ? hookOutput
            .listSync(recursive: true, followLinks: false)
            .whereType<File>()
            .where((file) => file.uri.pathSegments.last == fileName)
            .map((file) => file.path)
      : const Iterable<String>.empty();
  final candidates = <String>[
    ...hookCandidates,
    '$projectRoot/test/.dart_tool/lib/$fileName',
    '$projectRoot/.dart_tool/lib/$fileName',
  ];

  return candidates.firstWhere(
    (path) => File(path).existsSync(),
    orElse: () => candidates.first,
  );
}

VeNativeBindings openBindings() => VeNativeBindings();

void expectUnitLength(Float32List embedding, {double tolerance = 1e-3}) {
  var sum = 0.0;
  for (final value in embedding) {
    expect(value.isFinite, isTrue);
    sum += value * value;
  }
  expect(math.sqrt(sum), closeTo(1.0, tolerance));
}

class WorkerConfig {
  final String modelPath;
  final int outDim;
  final SendPort replyPort;

  WorkerConfig({
    required this.modelPath,
    required this.outDim,
    required this.replyPort,
  });
}

class WorkerResult {
  final String? error;

  WorkerResult({this.error});

  WorkerResult.error(this.error);
}

void failWorker(SendPort replyPort, String message) {
  replyPort.send(WorkerResult.error(message));
}

void incompatibleConfigWorker(WorkerConfig config) {
  () async {
    try {
      final embedder = await Embedder.open(
        modelPath: config.modelPath,
        outDim: config.outDim,
      );
      await embedder.close();
      failWorker(config.replyPort, 'Expected a shared-config mismatch');
    } on VeConfigMismatchException {
      config.replyPort.send(WorkerResult());
    } catch (e, st) {
      failWorker(config.replyPort, 'worker exception: $e\n$st');
    }
  }();
}

Future<List<WorkerResult>> spawnIncompatibleConfigWorkers({
  required int count,
  required String modelPath,
  required int outDim,
}) async {
  final receivePort = ReceivePort();
  final results = <WorkerResult>[];

  for (var i = 0; i < count; i++) {
    await Isolate.spawn(
      incompatibleConfigWorker,
      WorkerConfig(
        modelPath: modelPath,
        outDim: outDim,
        replyPort: receivePort.sendPort,
      ),
    );
  }

  await for (final message in receivePort) {
    results.add(message as WorkerResult);
    if (results.length == count) {
      receivePort.close();
      break;
    }
  }

  return results;
}

void expectWorkersSucceeded(List<WorkerResult> results) {
  for (final result in results) {
    expect(result.error, isNull, reason: result.error);
  }
}
