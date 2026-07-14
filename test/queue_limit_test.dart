import 'package:dart_vector_embedding/dart_vector_embedding.dart';
import 'package:test/test.dart';

import '_fixtures.dart';

void main() {
  test('excess queued requests fail with a queue-full error', () async {
    final embedder = await Embedder.open(modelPath: testModelPath, outDim: 256);

    try {
      final text = 'queue saturation input ' * 128;
      final futures = List.generate(256, (_) => embedder.embed(text));
      final results = await Future.wait(
        futures.map((future) async {
          try {
            await future;
            return null;
          } catch (error) {
            return error;
          }
        }),
      );

      expect(results.whereType<VeQueueFullException>(), isNotEmpty);
      expect(
        results.where((result) => result is! VeQueueFullException),
        everyElement(isNull),
      );
    } finally {
      await embedder.close();
    }
  });
}
