import 'package:test/test.dart';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';

import '_fixtures.dart';

void main() {
  test(
    'multiple isolates observe the same shared model configuration',
    () async {
      final mainEmbedder = await Embedder.open(
        modelPath: testModelPath,
        outDim: 256,
      );

      try {
        final results = await spawnIncompatibleConfigWorkers(
          count: 4,
          modelPath: testModelPath,
          outDim: 128,
        );

        expectWorkersSucceeded(results);
      } finally {
        await mainEmbedder.close();
      }
    },
  );
}
