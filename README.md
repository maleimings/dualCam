# DualCam RKNN Face ID (RK3576 · Android 14)

Real-time **dual-camera RGB + IR human face detection, anti-spoofing (liveness), and face recognition** Android application accelerated natively on the **Rockchip RK3576 dual-core NPU (RKNN)**.

## Key Features
- **Concurrent Dual USB Camera Streaming (Camera2 API)**: Automatically discovers external UVC USB cameras (e.g., binocular RGB + IR USB modules), supports USB hot-plugging, and streams both cameras simultaneously without CameraX concurrent-camera limitations.
- **Native RK3576 RKNN NPU Acceleration (`librknnrt.so` + C++17 JNI)**:
  - **SCRFD-500M (`det_500m_rk3576.rknn`)**: Runs two independent face + 5-point landmark detectors in parallel across **RK3576 NPU Core 0** (IR) and **NPU Core 1** (RGB).
  - **ArcFace MobileFaceNet (`w600k_mbf_rk3576.rknn`)**: Performs 5-point Umeyama similarity affine alignment to `112×112` RGB crops and extracts **512-D L2-normalized embeddings** on the NPU.
- **Binocular RGB + IR Anti-Spoofing (Liveness)**:
  - Auto-detects which USB camera is **IR** vs **RGB** via chroma saturation (with manual **Swap IR/RGB** toggle).
  - Verifies simultaneous IR face presence, binocular parallax geometry, and IR ROI luminance/contrast to block phone screen and photo spoofs (`IR Guard ON/OFF`).
- **On-Device Face Enrollment & Recognition**:
  - Persistent local face database supporting multi-sample enrollment per person, `112×112` aligned preview thumbnails, and adjustable cosine-similarity matching threshold.
  - Zero Google Play Services (GMS) dependency — runs 100% offline on AOSP Android 14.

## Hardware & Environment Requirements
- **SoC**: Rockchip **RK3576** running **Android 14** (`arm64-v8a`, `RKNPU driver >= v0.9.8`).
- **Cameras**: Dual USB cameras (recommended: binocular RGB + 850nm/940nm IR UVC module exposed via Android External Camera HAL).
- **Build Toolchain**: Android NDK `28.2.13676358`, CMake `3.22.1`, JDK 17/21, Android SDK 36 (`minSdk = 26`, `targetSdk = 34`).

## Project Structure
```text
app/src/main/
├── assets/models/
│   ├── det_500m_rk3576.rknn       # SCRFD-500M face & 5-point landmark detector (RK3576)
│   └── w600k_mbf_rk3576.rknn      # ArcFace MobileFaceNet 512-D recognizer (RK3576)
├── jniLibs/arm64-v8a/
│   └── librknnrt.so               # Rockchip RKNN Android runtime (v2.5.0)
├── cpp/
│   ├── CMakeLists.txt
│   ├── include/rknn_api.h
│   ├── rknn_face_engine.h/.cpp    # SCRFD decode, 5-pt Umeyama align, ArcFace RKNN runner
│   └── jni_bridge.cpp             # JNI bindings
└── kotlin/com/example/dualcamface/
    ├── camera/                    # Camera2 Dual-USB pipeline & YUV420->NV21 converter
    ├── detection/                 # Face & liveness data models
    ├── rknn/                      # Kotlin RKNN NPU pipeline wrapper
    ├── recognition/               # Binocular IR liveness verifier & persistent FaceDatabase
    └── ui/                        # Jetpack Compose dashboard, overlays & enrollment dialogs
```

## Build & Deploy
```bash
# Run unit tests and assemble debug APK
./gradlew testDebugUnitTest assembleDebug

# Install onto connected RK3576 device with CAMERA permission granted
adb install -r -g app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.example.dualcamface/.MainActivity
```

## Credits & Model Licenses
- RKNN Android Runtime (`librknnrt.so` & headers): [airockchip/rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2)
- Pre-compiled RK3576 `buffalo_s` SCRFD-500M & ArcFace (`w600k_mbf`) `.rknn` models: [immich-app/buffalo_s](https://huggingface.co/immich-app/buffalo_s) / [InsightFace](https://github.com/deepinsight/insightface) (subject to InsightFace model license).
