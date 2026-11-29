#include <jni.h>
#include <string>
#include <vector>
#include "rknn_face_engine.h"

namespace {

rknn_core_mask mapCoreMask(jint mask_id) {
  switch (mask_id) {
    case 1:
      return RKNN_NPU_CORE_0;
    case 2:
      return RKNN_NPU_CORE_1;
    case 3:
      return RKNN_NPU_CORE_0_1;
    default:
      return RKNN_NPU_CORE_AUTO;
  }
}

std::string jstringToString(JNIEnv* env, jstring jstr) {
  if (jstr == nullptr) return "";
  const char* chars = env->GetStringUTFChars(jstr, nullptr);
  std::string out(chars ? chars : "");
  if (chars) env->ReleaseStringUTFChars(jstr, chars);
  return out;
}

}  // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeCreateDetector(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring model_path,
    jint core_mask) {
  auto* det = new dualcam::RknnScrfdDetector();
  const std::string path = jstringToString(env, model_path);
  if (!det->init(path, mapCoreMask(core_mask))) {
    delete det;
    return 0L;
  }
  return reinterpret_cast<jlong>(det);
}

JNIEXPORT void JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeReleaseDetector(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
  if (handle != 0L) {
    auto* det = reinterpret_cast<dualcam::RknnScrfdDetector*>(handle);
    det->release();
    delete det;
  }
}

JNIEXPORT jstring JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeGetDetectorInfo(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle) {
  if (handle == 0L) return env->NewStringUTF("Uninitialized");
  auto* det = reinterpret_cast<dualcam::RknnScrfdDetector*>(handle);
  const auto& info = det->info();
  std::string desc = "RKNN " + info.sdk_version + " (" +
                     std::to_string(info.input_w) + "x" + std::to_string(info.input_h) + ")";
  return env->NewStringUTF(desc.c_str());
}

/**
 * Returns flattened float array: 15 floats per detected face:
 * [x1, y1, x2, y2, score, kps0x, kps0y, kps1x, kps1y, kps2x, kps2y, kps3x, kps3y, kps4x, kps4y]
 */
JNIEXPORT jfloatArray JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeDetectFaces(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jbyteArray nv21_array,
    jint width,
    jint height,
    jfloat score_threshold,
    jfloat nms_threshold) {
  if (handle == 0L || nv21_array == nullptr) {
    return env->NewFloatArray(0);
  }

  auto* det = reinterpret_cast<dualcam::RknnScrfdDetector*>(handle);
  jbyte* nv21_ptr = env->GetByteArrayElements(nv21_array, nullptr);
  if (nv21_ptr == nullptr) {
    return env->NewFloatArray(0);
  }

  auto boxes = det->detectNv21(
      reinterpret_cast<const uint8_t*>(nv21_ptr),
      width,
      height,
      score_threshold,
      nms_threshold);

  env->ReleaseByteArrayElements(nv21_array, nv21_ptr, JNI_ABORT);

  constexpr int kFloatsPerFace = 15;
  std::vector<float> flat;
  flat.reserve(boxes.size() * kFloatsPerFace);
  for (const auto& b : boxes) {
    flat.push_back(b.x1);
    flat.push_back(b.y1);
    flat.push_back(b.x2);
    flat.push_back(b.y2);
    flat.push_back(b.score);
    for (int i = 0; i < 10; ++i) {
      flat.push_back(b.kps[i]);
    }
  }

  jfloatArray result = env->NewFloatArray(static_cast<jsize>(flat.size()));
  if (!flat.empty()) {
    env->SetFloatArrayRegion(result, 0, static_cast<jsize>(flat.size()), flat.data());
  }
  return result;
}

JNIEXPORT jlong JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeCreateRecognizer(
    JNIEnv* env,
    jobject /*thiz*/,
    jstring model_path,
    jint core_mask) {
  auto* rec = new dualcam::RknnArcFaceRecognizer();
  const std::string path = jstringToString(env, model_path);
  if (!rec->init(path, mapCoreMask(core_mask))) {
    delete rec;
    return 0L;
  }
  return reinterpret_cast<jlong>(rec);
}

JNIEXPORT void JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeReleaseRecognizer(
    JNIEnv* /*env*/,
    jobject /*thiz*/,
    jlong handle) {
  if (handle != 0L) {
    auto* rec = reinterpret_cast<dualcam::RknnArcFaceRecognizer*>(handle);
    rec->release();
    delete rec;
  }
}

JNIEXPORT jfloatArray JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeExtractEmbedding(
    JNIEnv* env,
    jobject /*thiz*/,
    jlong handle,
    jbyteArray nv21_array,
    jint width,
    jint height,
    jfloatArray kps_array,
    jbyteArray out_aligned_rgb) {
  if (handle == 0L || nv21_array == nullptr || kps_array == nullptr) {
    return nullptr;
  }

  auto* rec = reinterpret_cast<dualcam::RknnArcFaceRecognizer*>(handle);
  jbyte* nv21_ptr = env->GetByteArrayElements(nv21_array, nullptr);
  jfloat* kps_ptr = env->GetFloatArrayElements(kps_array, nullptr);
  if (nv21_ptr == nullptr || kps_ptr == nullptr) {
    if (nv21_ptr) env->ReleaseByteArrayElements(nv21_array, nv21_ptr, JNI_ABORT);
    if (kps_ptr) env->ReleaseFloatArrayElements(kps_array, kps_ptr, JNI_ABORT);
    return nullptr;
  }

  float kps[10];
  for (int i = 0; i < 10; ++i) kps[i] = kps_ptr[i];

  std::vector<float> embedding;
  std::vector<uint8_t> aligned_rgb;
  const bool want_crop = (out_aligned_rgb != nullptr);

  const bool ok = rec->extractEmbeddingNv21(
      reinterpret_cast<const uint8_t*>(nv21_ptr),
      width,
      height,
      kps,
      embedding,
      want_crop ? &aligned_rgb : nullptr);

  env->ReleaseByteArrayElements(nv21_array, nv21_ptr, JNI_ABORT);
  env->ReleaseFloatArrayElements(kps_array, kps_ptr, JNI_ABORT);

  if (!ok || embedding.empty()) {
    return nullptr;
  }

  if (want_crop && aligned_rgb.size() == 112 * 112 * 3) {
    const jsize out_len = env->GetArrayLength(out_aligned_rgb);
    if (out_len >= 112 * 112 * 3) {
      env->SetByteArrayRegion(
          out_aligned_rgb, 0, 112 * 112 * 3,
          reinterpret_cast<const jbyte*>(aligned_rgb.data()));
    }
  }

  jfloatArray result = env->NewFloatArray(static_cast<jsize>(embedding.size()));
  env->SetFloatArrayRegion(result, 0, static_cast<jsize>(embedding.size()), embedding.data());
  return result;
}

JNIEXPORT jfloat JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeMeasureChromaSaturation(
    JNIEnv* env,
    jobject /*thiz*/,
    jbyteArray nv21_array,
    jint width,
    jint height) {
  if (nv21_array == nullptr) return 0.0f;
  jbyte* nv21_ptr = env->GetByteArrayElements(nv21_array, nullptr);
  if (nv21_ptr == nullptr) return 0.0f;
  const float sat = dualcam::computeNv21ChromaSaturation(
      reinterpret_cast<const uint8_t*>(nv21_ptr), width, height);
  env->ReleaseByteArrayElements(nv21_array, nv21_ptr, JNI_ABORT);
  return sat;
}

JNIEXPORT jfloatArray JNICALL
Java_com_example_dualcamface_rknn_RknnNative_nativeComputeIrRoiMetrics(
    JNIEnv* env,
    jobject /*thiz*/,
    jbyteArray nv21_array,
    jint width,
    jint height,
    jfloat x1,
    jfloat y1,
    jfloat x2,
    jfloat y2) {
  jfloatArray result = env->NewFloatArray(3);
  if (nv21_array == nullptr) return result;
  jbyte* nv21_ptr = env->GetByteArrayElements(nv21_array, nullptr);
  if (nv21_ptr == nullptr) return result;

  const auto m = dualcam::computeIrRoiMetrics(
      reinterpret_cast<const uint8_t*>(nv21_ptr), width, height, x1, y1, x2, y2);
  env->ReleaseByteArrayElements(nv21_array, nv21_ptr, JNI_ABORT);

  float vals[3] = {m.mean_luma, m.std_luma, m.edge_energy};
  env->SetFloatArrayRegion(result, 0, 3, vals);
  return result;
}

}  // extern "C"
