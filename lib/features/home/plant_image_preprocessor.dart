import 'dart:math' as math;
import 'dart:typed_data';

import 'package:image/image.dart' as img;

const maizeLeafGreenThreshold = 0.35;
const maizeSourceGreenThreshold = 0.05;
const _minimumComponentRatio = 0.01;
const _minimumLeafAspectRatio = 1.25;
const _cropPaddingRatio = 0.08;

Map<String, Object> isolateMaizeLeaf(Uint8List bytes) {
  final decoded = img.decodeImage(bytes);
  if (decoded == null) {
    throw const FormatException('Unsupported image file.');
  }
  final image = img.bakeOrientation(decoded);
  final scale = 640 / math.max(image.width, image.height);
  final workingImage = scale < 1
      ? img.copyResize(
          image,
          width: (image.width * scale).round(),
          height: (image.height * scale).round(),
        )
      : image;
  final width = workingImage.width;
  final height = workingImage.height;
  final totalPixels = width * height;
  final mask = Uint8List(totalPixels);
  var greenCount = 0;

  for (var y = 0; y < height; y++) {
    for (var x = 0; x < width; x++) {
      final index = y * width + x;
      if (_isGreenLeafPixel(workingImage.getPixel(x, y))) {
        mask[index] = 1;
        greenCount++;
      }
    }
  }

  final greenRatio = greenCount / totalPixels;
  if (greenRatio < maizeSourceGreenThreshold) {
    return <String, Object>{
      'accepted': false,
      'sourceGreenRatio': greenRatio,
      'rejection': 'insufficientGreen',
    };
  }

  final visited = Uint8List(totalPixels);
  final queue = List<int>.filled(totalPixels, 0);
  var largestCount = 0;
  var largestPixels = <int>[];
  var largestSumX = 0.0;
  var largestSumY = 0.0;
  var largestSumXX = 0.0;
  var largestSumYY = 0.0;
  var largestSumXY = 0.0;

  for (var start = 0; start < totalPixels; start++) {
    if (mask[start] == 0 || visited[start] == 1) continue;

    var head = 0;
    var tail = 0;
    var sumX = 0.0;
    var sumY = 0.0;
    var sumXX = 0.0;
    var sumYY = 0.0;
    var sumXY = 0.0;
    queue[tail++] = start;
    visited[start] = 1;

    while (head < tail) {
      final index = queue[head++];
      final x = index % width;
      final y = index ~/ width;
      sumX += x;
      sumY += y;
      sumXX += x * x;
      sumYY += y * y;
      sumXY += x * y;

      for (
        var neighborY = math.max(0, y - 1);
        neighborY <= math.min(height - 1, y + 1);
        neighborY++
      ) {
        for (
          var neighborX = math.max(0, x - 1);
          neighborX <= math.min(width - 1, x + 1);
          neighborX++
        ) {
          final neighbor = neighborY * width + neighborX;
          if (mask[neighbor] == 1 && visited[neighbor] == 0) {
            visited[neighbor] = 1;
            queue[tail++] = neighbor;
          }
        }
      }
    }

    if (tail > largestCount) {
      largestCount = tail;
      largestPixels = queue.sublist(0, tail);
      largestSumX = sumX;
      largestSumY = sumY;
      largestSumXX = sumXX;
      largestSumYY = sumYY;
      largestSumXY = sumXY;
    }
  }

  final componentRatio = largestCount / totalPixels;
  final meanX = largestSumX / largestCount;
  final meanY = largestSumY / largestCount;
  final varianceX = largestSumXX / largestCount - meanX * meanX;
  final varianceY = largestSumYY / largestCount - meanY * meanY;
  final covariance = largestSumXY / largestCount - meanX * meanY;
  final spread = math.sqrt(
    (math.pow(varianceX - varianceY, 2) / 4) + math.pow(covariance, 2),
  );
  final majorVariance = (varianceX + varianceY) / 2 + spread;
  final minorVariance = (varianceX + varianceY) / 2 - spread;
  final aspectRatio = math.sqrt(majorVariance / math.max(minorVariance, 1e-6));
  if (componentRatio < _minimumComponentRatio ||
      aspectRatio < _minimumLeafAspectRatio) {
    return <String, Object>{
      'accepted': false,
      'sourceGreenRatio': greenRatio,
      'rejection': 'unclearLeaf',
    };
  }

  final angle = math.atan2(2 * covariance, varianceX - varianceY) / 2;
  final axisX = math.cos(angle);
  final axisY = math.sin(angle);
  var minimumAlong = double.infinity;
  var maximumAlong = double.negativeInfinity;
  var minimumAcross = double.infinity;
  var maximumAcross = double.negativeInfinity;
  for (final index in largestPixels) {
    final deltaX = index % width - meanX;
    final deltaY = index ~/ width - meanY;
    final along = deltaX * axisX + deltaY * axisY;
    final across = -deltaX * axisY + deltaY * axisX;
    minimumAlong = math.min(minimumAlong, along);
    maximumAlong = math.max(maximumAlong, along);
    minimumAcross = math.min(minimumAcross, across);
    maximumAcross = math.max(maximumAcross, across);
  }

  final leafWidth = maximumAlong - minimumAlong + 1;
  final leafHeight = maximumAcross - minimumAcross + 1;
  final paddingX = (leafWidth * _cropPaddingRatio).round();
  final paddingY = (leafHeight * _cropPaddingRatio).round();
  final cropWidth = (leafWidth + paddingX * 2).ceil();
  final cropHeight = (leafHeight + paddingY * 2).ceil();
  final cropped = img.Image(width: cropWidth, height: cropHeight);
  for (var y = 0; y < cropHeight; y++) {
    for (var x = 0; x < cropWidth; x++) {
      final along = minimumAlong - paddingX + x;
      final across = minimumAcross - paddingY + y;
      final sourceX = (meanX + along * axisX - across * axisY).round().clamp(
        0,
        width - 1,
      );
      final sourceY = (meanY + along * axisY + across * axisX).round().clamp(
        0,
        height - 1,
      );
      cropped.setPixel(x, y, workingImage.getPixel(sourceX, sourceY));
    }
  }

  final candidateGreenRatio = greenPixelRatio(cropped);
  if (candidateGreenRatio < maizeLeafGreenThreshold) {
    return <String, Object>{
      'accepted': false,
      'sourceGreenRatio': greenRatio,
      'candidateGreenRatio': candidateGreenRatio,
      'rejection': 'insufficientCandidateGreen',
    };
  }

  final resizedForModel = img.copyResize(
    cropped,
    width: 224,
    height: 224,
    interpolation: img.Interpolation.linear,
  );

  return <String, Object>{
    'accepted': true,
    'sourceGreenRatio': greenRatio,
    'candidateGreenRatio': candidateGreenRatio,
    'imageBytes': Uint8List.fromList(img.encodeJpg(cropped, quality: 95)),
    'nhwcInput': preprocessTfliteNhwcInput(resizedForModel),
  };
}

Float32List preprocessTfliteNhwcInput(img.Image image) {
  const means = [0.485, 0.456, 0.406];
  const standardDeviations = [0.229, 0.224, 0.225];
  final buffer = Float32List(image.width * image.height * 3);
  var index = 0;

  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      buffer[index++] = (pixel.r / 255 - means[0]) / standardDeviations[0];
      buffer[index++] = (pixel.g / 255 - means[1]) / standardDeviations[1];
      buffer[index++] = (pixel.b / 255 - means[2]) / standardDeviations[2];
    }
  }
  return buffer;
}

Float32List preprocessMaizeDetectorInput(img.Image image) {
  const means = [0.485, 0.456, 0.406];
  const standardDeviations = [0.229, 0.224, 0.225];
  final planeSize = image.width * image.height;
  final buffer = Float32List(3 * planeSize);

  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      final pixel = image.getPixel(x, y);
      final offset = y * image.width + x;
      buffer[offset] = (pixel.r / 255 - means[0]) / standardDeviations[0];
      buffer[planeSize + offset] =
          (pixel.g / 255 - means[1]) / standardDeviations[1];
      buffer[2 * planeSize + offset] =
          (pixel.b / 255 - means[2]) / standardDeviations[2];
    }
  }
  return buffer;
}

bool _isGreenLeafPixel(img.Pixel pixel) {
  final red = pixel.r / 255;
  final green = pixel.g / 255;
  final blue = pixel.b / 255;
  final maximum = math.max(red, math.max(green, blue));
  final minimum = math.min(red, math.min(green, blue));
  final delta = maximum - minimum;

  var hue = 0.0;
  if (delta != 0) {
    if (maximum == red) {
      hue = 60 * (((green - blue) / delta) % 6);
    } else if (maximum == green) {
      hue = 60 * ((blue - red) / delta + 2);
    } else {
      hue = 60 * ((red - green) / delta + 4);
    }
  }
  if (hue < 0) hue += 360;

  final saturation = maximum == 0 ? 0 : delta / maximum;
  return hue >= 50 &&
      hue <= 180 &&
      saturation >= 40 / 255 &&
      maximum >= 40 / 255;
}

img.Image centerCropToSquare(img.Image image) {
  final size = image.width < image.height ? image.width : image.height;
  return img.copyCrop(
    image,
    x: (image.width - size) ~/ 2,
    y: (image.height - size) ~/ 2,
    width: size,
    height: size,
  );
}

double greenPixelRatio(img.Image image) {
  var greenPixels = 0;
  final totalPixels = image.width * image.height;

  for (var y = 0; y < image.height; y++) {
    for (var x = 0; x < image.width; x++) {
      if (_isGreenLeafPixel(image.getPixel(x, y))) greenPixels++;
    }
  }

  return greenPixels / totalPixels;
}
