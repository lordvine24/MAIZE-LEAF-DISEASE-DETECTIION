import 'dart:typed_data';

class OrtValue {
  Object? get value => null;

  void release() {}
}

class OrtValueTensor extends OrtValue {
  static OrtValueTensor createTensorWithDataList(
    List data, [
    List<int>? shape,
  ]) {
    throw UnsupportedError('On-device model scanning is not available on web.');
  }
}

class OrtRunOptions {
  void release() {}
}

class OrtSessionOptions {
  void release() {}
}

class OrtSession {
  OrtSession.fromBuffer(Uint8List modelBuffer, OrtSessionOptions options) {
    throw UnsupportedError('On-device model scanning is not available on web.');
  }

  List<String> get inputNames => const [];

  List<String> get outputNames => const [];

  Future<List<OrtValue?>?> runAsync(
    OrtRunOptions runOptions,
    Map<String, OrtValue> inputs, [
    List<String>? outputNames,
  ]) async {
    throw UnsupportedError('On-device model scanning is not available on web.');
  }

  void release() {}
}
