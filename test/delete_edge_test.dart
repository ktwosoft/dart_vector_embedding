import 'package:test/test.dart';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';

import '_fixtures.dart';

void main() {
  test('closing one handle does not invalidate another live handle', () async {
    final first = await Embedder.open(modelPath: testModelPath, outDim: 256);
    final second = await Embedder.open(modelPath: testModelPath, outDim: 256);

    try {
      await first.close();

      final embedding = await second.embed('second handle still works');
      expect(embedding, hasLength(256));
      expectUnitLength(embedding);
    } finally {
      await second.close();
    }
  });
}
