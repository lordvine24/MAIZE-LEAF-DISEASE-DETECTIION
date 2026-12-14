import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:image/image.dart' as img;
import 'package:chloroscan/features/home/plant_image_preprocessor.dart';

void main() {
  test('center-crops landscape images to a square', () {
    final image = img.Image(width: 4, height: 2);
    image.setPixel(0, 0, img.ColorRgb8(255, 0, 0));
    image.setPixel(1, 0, img.ColorRgb8(0, 255, 0));
    image.setPixel(2, 0, img.ColorRgb8(0, 0, 255));
    image.setPixel(3, 0, img.ColorRgb8(255, 255, 0));

    final cropped = centerCropToSquare(image);

    expect(cropped.width, 2);
    expect(cropped.height, 2);
    expect(cropped.getPixel(0, 0).g, 255);
    expect(cropped.getPixel(1, 0).b, 255);
  });

  test('center-crops portrait images to a square', () {
    final image = img.Image(width: 2, height: 4);

    final cropped = centerCropToSquare(image);

    expect(cropped.width, 2);
    expect(cropped.height, 2);
  });

  test('counts green pixels using HSV hue, saturation, and value bounds', () {
    final image = img.Image(width: 4, height: 1);
    image.setPixel(0, 0, img.ColorRgb8(0, 128, 0));
    image.setPixel(1, 0, img.ColorRgb8(0, 255, 0));
    image.setPixel(2, 0, img.ColorRgb8(255, 0, 0));
    image.setPixel(3, 0, img.ColorRgb8(0, 30, 0));

    expect(greenPixelRatio(image), 0.5);
  });

  test('normalizes the ONNX detector input as RGB channels in CHW order', () {
    final image = img.Image(width: 224, height: 224);
    img.fill(image, color: img.ColorRgb8(255, 128, 0));

    final input = preprocessMaizeDetectorInput(image);
    const planeSize = 224 * 224;

    expect(input, hasLength(3 * planeSize));
    expect(input[0], closeTo((1 - 0.485) / 0.229, 1e-6));
    expect(input[planeSize], closeTo((128 / 255 - 0.456) / 0.224, 1e-6));
    expect(input[2 * planeSize], closeTo((0 - 0.406) / 0.225, 1e-6));
  });

  test('normalizes NHWC TFLite input as interleaved RGB floats', () {
    final image = img.Image(width: 224, height: 224);
    img.fill(image, color: img.ColorRgb8(255, 128, 0));

    final input = preprocessTfliteNhwcInput(image);

    expect(input, hasLength(224 * 224 * 3));
    expect(input[0], closeTo((1 - 0.485) / 0.229, 1e-6));
    expect(input[1], closeTo((128 / 255 - 0.456) / 0.224, 1e-6));
    expect(input[2], closeTo((0 - 0.406) / 0.225, 1e-6));
  });

  test('isolates a diagonal leaf from a soil background', () {
    final image = img.Image(width: 220, height: 180);
    img.fill(image, color: img.ColorRgb8(120, 75, 35));

    for (var y = 0; y < image.height; y++) {
      for (var x = 0; x < image.width; x++) {
        final along = ((x - 24) * 0.83 + (y - 145) * -0.55);
        final across = ((x - 24) * 0.55 + (y - 145) * 0.83);
        if (along >= 0 && along <= 205 && across.abs() <= 15) {
          image.setPixel(x, y, img.ColorRgb8(35, 155, 50));
        }
      }
    }

    final result = isolateMaizeLeaf(Uint8List.fromList(img.encodeJpg(image)));

    expect(result['accepted'], isTrue);
    expect(result['candidateGreenRatio'], greaterThanOrEqualTo(0.35));
    final crop = img.decodeImage(result['imageBytes']! as Uint8List);
    expect(crop, isNotNull);
    expect(crop!.width, greaterThan(crop.height * 3));
  });

  test('accepts a smaller elongated leaf in the frame', () {
    final image = img.Image(width: 220, height: 180);
    img.fill(image, color: img.ColorRgb8(120, 75, 35));
    for (var y = 81; y < 99; y++) {
      for (var x = 56; x < 166; x++) {
        image.setPixel(x, y, img.ColorRgb8(35, 155, 50));
      }
    }

    final result = isolateMaizeLeaf(Uint8List.fromList(img.encodeJpg(image)));

    expect(result['accepted'], isTrue);
  });

  test('rejects images with mostly soil and scattered green noise', () {
    final image = img.Image(width: 160, height: 120);
    img.fill(image, color: img.ColorRgb8(120, 75, 35));
    for (var y = 5; y < image.height; y += 14) {
      for (var x = 5; x < image.width; x += 16) {
        image.setPixel(x, y, img.ColorRgb8(35, 155, 50));
      }
    }

    final result = isolateMaizeLeaf(Uint8List.fromList(img.encodeJpg(image)));

    expect(result['accepted'], isFalse);
    expect(result['rejection'], 'insufficientGreen');
  });

  test('rejects a compact green region as an unclear leaf', () {
    final image = img.Image(width: 160, height: 120);
    img.fill(image, color: img.ColorRgb8(120, 75, 35));
    for (var y = 25; y < 95; y++) {
      for (var x = 45; x < 115; x++) {
        image.setPixel(x, y, img.ColorRgb8(35, 155, 50));
      }
    }

    final result = isolateMaizeLeaf(Uint8List.fromList(img.encodeJpg(image)));

    expect(result['accepted'], isFalse);
    expect(result['rejection'], 'unclearLeaf');
  });
}
