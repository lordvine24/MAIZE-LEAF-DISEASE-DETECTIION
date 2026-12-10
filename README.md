# ChloroScan

ChloroScan is a Flutter app for screening maize leaves for common disease
symptoms. A user takes or selects a leaf photo, crops it, and runs an
on-device machine-learning pipeline. The app displays a result with confidence,
symptoms to look for, and cautious next-step guidance. Users can also listen to
the result using text-to-speech.

> **Important:** ChloroScan provides an image-based screening result, not a
> confirmed diagnosis. Image quality, lighting, and crop conditions can affect
> results. Confirm suspected disease with a local agricultural extension
> officer before treating a plant, and always follow product labels.

## Features

- Email and password authentication, with Google Sign-In support.
- Capture a photo or choose one from the gallery.
- Crop the image around a single leaf before scanning.
- Run maize verification and disease classification on the device.
- See a confidence score, likely symptoms, and practical follow-up guidance.
- Read the result and recommendations aloud, with a stop control.
- Save scans to the signed-in user's history and browse or delete the latest
  20 scans.
- Store captured scan images locally on the device.

## Disease classes

For images accepted as maize leaves, the classifier predicts one of four
classes:

| Class | Meaning |
|---|---|
| Gray Leaf Spot | Possible gray leaf spot |
| Healthy Leaf | No clear disease symptoms identified in the image |
| Northern Corn Leaf Blight | Possible northern corn leaf blight |
| Maize Rust | Possible maize rust |

Predictions below 60% classifier confidence are marked **uncertain** and
include guidance not to treat based on that result alone. Images that do not
pass maize verification are returned as “Not a maize leaf.”

## How scanning works

1. The app isolates a clear leaf region and resizes it to 224 × 224 pixels.
2. The ONNX hybrid detector receives ImageNet-normalized RGB input at 0°, 90°,
   180°, and 270°.
3. It averages Stage A (one-class SVM) and Stage B (binary SVC) scores across
   those rotations, accepting only scores at or above -0.3615 and 0.4545,
   respectively.
4. If accepted, a TensorFlow Lite model predicts one of the four disease
   classes. Softmax probabilities are used to choose the result and calculate
   its confidence.
5. The app presents symptoms and general guidance associated with the result.
   The result can be read aloud on demand.

Both models are bundled under `assets/models/`; inference does not call a
remote model API. Saving a scan to history requires Firebase connectivity and
a signed-in user.

## Tech stack

- **Flutter / Dart** — cross-platform application
- **Riverpod** — application state and dependency management
- **GoRouter** — navigation
- **ONNX Runtime** (`onnxruntime`) — on-device hybrid maize detector
- **TensorFlow Lite** (`tflite_flutter`) — on-device disease classifier
- **Firebase Authentication** — user sign-in
- **Firebase Realtime Database** — user profiles and scan history
- **Flutter TTS** (`flutter_tts`) — spoken scan results

## Requirements

- Flutter SDK with Dart 3.9 or later (the project specifies Dart `^3.9.2`)
- Android or iOS device/emulator for on-device scanning
- A configured Firebase project for authentication and cloud scan history
- Android Studio / Android SDK for Android builds, or Xcode for iOS builds

Scanning is not available on web because both on-device model runtimes are
disabled for that platform. The app displays a message if a web user attempts
to scan.

## Getting started

### 1. Get the code and dependencies

```bash
git clone https://github.com/lordvine24/MAIZE-LEAF-DISEASE-DETECTIION.git
cd MAIZE-LEAF-DISEASE-DETECTIION
flutter pub get
```

### 2. Configure Firebase

Firebase configuration is generated locally and is intentionally not tracked
in Git. To configure the app:

1. Create or select a Firebase project.
2. Enable Email/Password and Google authentication providers.
3. Set up Firebase Realtime Database and configure rules so users can only
   access their own profile and scans.
4. Install the FlutterFire CLI and run `flutterfire configure` from the project
   root. This generates `lib/firebase_options.dart` and the platform
   configuration files needed for your registered apps. These files are
   ignored by Git; do not force-add them.
5. For Google Sign-In, complete the platform-specific OAuth setup, including
   Android signing certificate fingerprints.

Firebase API keys used by client apps are not server-side secrets and may be
extractable from a built app. Restrict each key in Google Cloud to the required
APIs and app platforms, and never rely on key secrecy for authorization. Do not
use open database rules in production; enforce user-specific access in Firebase
Realtime Database rules.

### 3. Run the app

Connect a supported device or start an emulator, then run:

```bash
flutter run
```

To build an Android debug APK:

```bash
flutter build apk --debug
```

### 4. Scan a leaf

1. Sign in or create an account.
2. Open **Plant Scan** and take a photo or choose one from the gallery.
3. Crop around one clear maize leaf and continue.
4. Tap **Analyze Photo**.
5. Review the result, confidence, symptoms, and guidance. Tap **Read result
   aloud** to hear the result; tap **Stop reading** to stop playback.

Use a close, sharp, well-lit photo of a single leaf. Avoid blur, harsh glare,
and distant shots.

## Project layout

```text
lib/
  app.dart                           App widget and theme/router wiring
  main.dart                         Firebase initialization and app startup
  core/
    providers/                       Firebase/auth providers
    router/                          App routes and auth redirects
    theme/                           Light and dark themes
  features/
    auth/                             Sign-in and registration
    home/
      plant_inference_service.dart    Model loading and prediction pipeline
      plant_image_preprocessor.dart   Image cropping/preprocessing helpers
      ui/                             Home, scan, crop, and history screens
    profile/                          Profile and scan-history data access
  shared/                             Shared models, utilities, and widgets
assets/
  models/                             ONNX maize detector and TFLite classifier
  images/                             App images
test/                                 Flutter tests
```

## Development

Run static analysis:

```bash
flutter analyze
```

Run tests:

```bash
flutter test
```

The test directory contains tests for disease labels, image preprocessing,
cropping, and informational UI. Some existing widget tests may need updates:
the default smoke test references a `MyApp` widget that is not the current
application root.

## Data and privacy notes

- Image classification runs locally on the device.
- Scan-result records are stored in Firebase Realtime Database under the
  signed-in user's account.
- Captured images are stored locally; the scan history stores a local image
  path rather than uploading the image itself.
- Firebase project configuration is specific to the app owner. Forks should
  configure their own Firebase project and database rules.

## Model files

The scan pipeline expects these model files to be included as Flutter assets:

- `assets/models/hybrid_maize_detector.onnx`
- `assets/models/model2_classifier.tflite`

The hybrid ONNX detector is approximately 9.6 MB. The disease classifier is
approximately 98 MB. GitHub may warn that it exceeds
the recommended 50 MB file size. For future large model updates, consider Git
LFS or a dedicated model-artifact hosting solution.
