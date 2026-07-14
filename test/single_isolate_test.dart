import 'package:test/test.dart';

import 'package:dart_vector_embedding/dart_vector_embedding.dart';

import '_fixtures.dart';

void main() {
  test('open -> embed -> embedBatch', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);
    try {
      final single = await embedder.embed(
        'Which planet is known as the Red Planet?',
      );
      expect(single, hasLength(256));
      expectUnitLength(single);

      final batch = await embedder.embedBatch([
        'Mars is the Red Planet.',
        'Saturn has prominent rings.',
      ]);
      expect(batch, hasLength(2));
      expect(batch[0], hasLength(256));
      expect(batch[1], hasLength(256));
      expectUnitLength(batch[0]);
      expectUnitLength(batch[1]);
      expect(embedder.outDim, equals(256));
    } finally {
      await embedder.close();
    }
  });

  test(
    'same path with incompatible shared config throws config mismatch',
    () async {
      final first = await Embedder.open(modelPath: testModelPath, outDim: 256);
      try {
        await expectLater(
          Embedder.open(modelPath: testModelPath, outDim: 128),
          throwsA(isA<VeConfigMismatchException>()),
        );
      } finally {
        await first.close();
      }
    },
  );

  test('missing model path throws load exception', () async {
    await expectLater(
      Embedder.open(modelPath: 'models/does-not-exist.gguf'),
      throwsA(isA<VeLoadException>()),
    );
  });

  test('double close is a no-op and using a closed embedder fails', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);
    await embedder.close();
    await embedder.close();

    expect(
      () => embedder.embed('should fail'),
      throwsA(isA<VeNativeException>()),
    );
  });
}
