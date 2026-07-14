import 'package:dart_vector_embedding/dart_vector_embedding.dart';
import 'package:test/test.dart';

import '_fixtures.dart';

void main() {
  test('embedded NUL characters are rejected', () async {
    await expectLater(
      Embedder.open(modelPath: '$testModelPath\u0000unexpected-suffix'),
      throwsA(isA<VeInvalidArgumentException>()),
    );

    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);
    try {
      await expectLater(
        embedder.embed('valid prefix\u0000ignored suffix'),
        throwsA(isA<VeInvalidArgumentException>()),
      );
      await expectLater(
        embedder.embedBatch(['valid prefix\u0000ignored suffix']),
        throwsA(isA<VeInvalidArgumentException>()),
      );
    } finally {
      await embedder.close();
    }
  });

  test('oversized text is rejected before embedding', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);
    try {
      await expectLater(
        embedder.embed('a' * (1024 * 1024 + 1)),
        throwsA(isA<VeInvalidArgumentException>()),
      );
    } finally {
      await embedder.close();
    }
  });

  test('oversized batches are rejected before embedding', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);
    try {
      await expectLater(
        embedder.embedBatch(List.filled(257, 'batch item')),
        throwsA(isA<VeInvalidArgumentException>()),
      );
    } finally {
      await embedder.close();
    }
  });

  test('aggregate batch text is bounded', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);
    try {
      final largeItem = 'a' * (1024 * 1024);
      await expectLater(
        embedder.embedBatch(List.filled(5, largeItem)),
        throwsA(isA<VeInvalidArgumentException>()),
      );
    } finally {
      await embedder.close();
    }
  });
}
