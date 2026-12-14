import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:chloroscan/features/home/plant_image_preprocessor.dart';

void main() {
  test('isolateMaizeLeaf processes a real maize leaf image cleanly and fast', () {
    final file = File('eval_dataset_v2/maize_healthy_clean/004.jpg');
    if (!file.existsSync()) {
      return;
    }

    final bytes = file.readAsBytesSync();
    final stopwatch = Stopwatch()..start();
    final result = isolateMaizeLeaf(bytes);
    stopwatch.stop();

    expect(result['accepted'], isTrue);
    expect(result['nhwcInput'], isA<Float32List>());
    expect((result['nhwcInput']! as Float32List).length, 224 * 224 * 3);
    expect(stopwatch.elapsedMilliseconds, lessThan(3000));
  });

  test('isolateMaizeLeaf rejects real soil image before model inference', () {
    final file = File('eval_dataset_v2/non_maize_general/002.jpg');
    if (!file.existsSync()) {
      return;
    }

    final result = isolateMaizeLeaf(file.readAsBytesSync());

    expect(result['accepted'], isFalse);
    expect(result['rejection'], 'insufficientGreen');
  });
}
