import 'package:test/test.dart';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';

import '_fixtures.dart';

void main() {
  test('reopen after last close creates a working native runtime', () async {
    final first = await Embedder.open(modelPath: testModelPath, outDim: 256);
    await first.close();

    final second = await Embedder.open(modelPath: testModelPath, outDim: 256);
    try {
      final embedding = await second.embed('reopen probe');
      expect(embedding, hasLength(256));
      expectUnitLength(embedding);
    } finally {
      await second.close();
    }
  });
}
