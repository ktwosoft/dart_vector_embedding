import 'dart:io';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';

const _defaultModelPath = 'models/embeddinggemma-300M-qat-Q4_0.gguf';
const _defaultIterations = 50;
const _warmupIterations = 5;

Future<void> main(List<String> args) async {
  final modelPath = args.isNotEmpty
      ? args[0]
      : Platform.environment['DART_VECTOR_EMBEDDING_TEST_MODEL'] ??
            _defaultModelPath;
  final iterations = args.length > 1
      ? int.tryParse(args[1]) ?? 0
      : _defaultIterations;

  if (iterations <= 0) {
    stderr.writeln(
      'usage: dart run benchmark/embed_benchmark.dart '
      '[model-path] [positive-iterations]',
    );
    exitCode = 64;
    return;
  }
  if (!File(modelPath).existsSync()) {
    stderr.writeln('Model not found: $modelPath');
    stderr.writeln('See the Running Tests section in README.md.');
    exitCode = 66;
    return;
  }

  final embedder = await Embedder.open(modelPath: modelPath, outDim: 256);
  try {
    for (var i = 0; i < _warmupIterations; i++) {
      await embedder.embed(_textFor(i));
    }

    final stopwatch = Stopwatch()..start();
    for (var i = 0; i < iterations; i++) {
      await embedder.embed(_textFor(i));
    }
    stopwatch.stop();

    final averageMilliseconds =
        stopwatch.elapsedMicroseconds / iterations / 1000;
    stdout.writeln('model: $modelPath');
    stdout.writeln('dimensions: ${embedder.outDim}');
    stdout.writeln('warmup iterations: $_warmupIterations');
    stdout.writeln('measured iterations: $iterations');
    stdout.writeln(
      'average embed duration: '
      '${averageMilliseconds.toStringAsFixed(3)} ms',
    );
  } finally {
    await embedder.close();
  }
}

String _textFor(int index) =>
    'Embedding benchmark request $index: compare local semantic search '
    'documents using a compact vector representation.';
