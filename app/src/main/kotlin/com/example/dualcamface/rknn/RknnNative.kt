package com.example.dualcamface.rknn

import android.content.Context
import android.util.Log
import java.io.File
import java.io.FileOutputStream

object RknnNative {
  private const val TAG = "RknnNative"

  const val CORE_AUTO = 0
  const val CORE_0 = 1
  const val CORE_1 = 2
  const val CORE_0_1 = 3

  @Volatile
  var isLoaded: Boolean = false
    private set

  @Volatile
  var loadError: String? = null
    private set

  init {
    try {
      System.loadLibrary("rknnrt")
      System.loadLibrary("dualcam_rknn")
      isLoaded = true
      Log.i(TAG, "Successfully loaded librknnrt.so and libdualcam_rknn.so")
    } catch (t: Throwable) {
      isLoaded = false
      loadError = t.message ?: t::class.java.simpleName
      Log.e(TAG, "Failed loading RKNN native libraries", t)
    }
  }

  fun extractAssetModel(context: Context, assetPath: String, fileName: String): File {
    val modelsDir = File(context.filesDir, "rknn_models").apply { mkdirs() }
    val outFile = File(modelsDir, fileName)
    val expectedSize = try {
      context.assets.openFd(assetPath).use { it.length }
    } catch (_: Exception) {
      -1L
    }
    if (outFile.exists() && outFile.length() > 0 && (expectedSize <= 0L || outFile.length() == expectedSize)) {
      return outFile
    }
    context.assets.open(assetPath).use { input ->
      FileOutputStream(outFile).use { output ->
        input.copyTo(output, bufferSize = 64 * 1024)
      }
    }
    Log.i(TAG, "Extracted RKNN model $assetPath -> ${outFile.absolutePath} (${outFile.length()} bytes)")
    return outFile
  }

  external fun nativeCreateDetector(modelPath: String, coreMask: Int): Long
  external fun nativeReleaseDetector(handle: Long)
  external fun nativeGetDetectorInfo(handle: Long): String
  external fun nativeDetectFaces(
    handle: Long,
    nv21: ByteArray,
    width: Int,
    height: Int,
    scoreThreshold: Float,
    nmsThreshold: Float,
  ): FloatArray

  external fun nativeCreateRecognizer(modelPath: String, coreMask: Int): Long
  external fun nativeReleaseRecognizer(handle: Long)
  external fun nativeExtractEmbedding(
    handle: Long,
    nv21: ByteArray,
    width: Int,
    height: Int,
    kps: FloatArray,
    outAlignedRgb: ByteArray?,
  ): FloatArray?

  external fun nativeMeasureChromaSaturation(
    nv21: ByteArray,
    width: Int,
    height: Int,
  ): Float

  external fun nativeComputeIrRoiMetrics(
    nv21: ByteArray,
    width: Int,
    height: Int,
    x1: Float,
    y1: Float,
    x2: Float,
    y2: Float,
  ): FloatArray
}
