import 'package:test/test.dart';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';

import '_fixtures.dart';

void main() {
  test('embedder reports native output dimension requested by open', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 128);

    try {
      expect(embedder.outDim, equals(128));
      final embedding = await embedder.embed('dimension probe');
      expect(embedding, hasLength(128));
      expectUnitLength(embedding);
    } finally {
      await embedder.close();
    }
  });
}
