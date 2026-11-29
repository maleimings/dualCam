package com.example.dualcamface.rknn

import android.content.Context
import android.graphics.RectF
import android.os.SystemClock
import android.util.Log
import com.example.dualcamface.camera.CameraFrame
import com.example.dualcamface.detection.FaceLandmarkPoint
import com.example.dualcamface.detection.IrRoiStats
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors

data class RawRknnDetection(
  val box: RectF,
  val score: Float,
  val landmarks5: FloatArray,
  val landmarkPoints: List<FaceLandmarkPoint>,
)

data class RknnDetectOutput(
  val detections: List<RawRknnDetection>,
  val inferenceTimeMs: Long,
)

data class RknnEmbeddingOutput(
  val embedding: FloatArray,
  val alignedRgb112: ByteArray?,
  val inferenceTimeMs: Long,
)

/**
 * Dual-core RK3576 RKNN NPU engine running:
 * - Slot 0 SCRFD-500M face/landmark detector pinned to NPU Core 0
 * - Slot 1 SCRFD-500M face/landmark detector pinned to NPU Core 1
 * - Shared ArcFace MobileFaceNet (w600k_mbf) 512-D face recognizer on RKNN NPU
 */
class RknnFacePipeline(private val context: Context) {
  companion object {
    private const val TAG = "RknnFacePipeline"
    private const val DET_ASSET = "models/det_500m_rk3576.rknn"
    private const val REC_ASSET = "models/w600k_mbf_rk3576.rknn"
    private const val FLOATS_PER_FACE = 15
    private val LANDMARK_NAMES = arrayOf("L_Eye", "R_Eye", "Nose", "L_Mouth", "R_Mouth")
  }

  private val lock = Any()
  private val detectorHandles = LongArray(2) { 0L }
  private var recognizerHandle: Long = 0L
  private var initialized = false

  val slotExecutors: Array<ExecutorService> = arrayOf(
    Executors.newSingleThreadExecutor { r -> Thread(r, "RKNN-NPU-Slot0") },
    Executors.newSingleThreadExecutor { r -> Thread(r, "RKNN-NPU-Slot1") },
  )

  @Volatile
  var runtimeInfo: String = "Initializing RKNN NPU..."
    private set

  @Volatile
  var initError: String? = null
    private set

  fun init(): Boolean {
    synchronized(lock) {
      if (initialized) return true
      if (!RknnNative.isLoaded) {
        initError = "Failed loading RKNN library: ${RknnNative.loadError}"
        runtimeInfo = initError!!
        return false
      }

      try {
        val detFile = RknnNative.extractAssetModel(context, DET_ASSET, "det_500m_rk3576.rknn")
        val recFile = RknnNative.extractAssetModel(context, REC_ASSET, "w600k_mbf_rk3576.rknn")

        val h0 = RknnNative.nativeCreateDetector(detFile.absolutePath, RknnNative.CORE_0)
        val h1 = RknnNative.nativeCreateDetector(detFile.absolutePath, RknnNative.CORE_1)
        val rec = RknnNative.nativeCreateRecognizer(recFile.absolutePath, RknnNative.CORE_AUTO)

        if (h0 == 0L || h1 == 0L || rec == 0L) {
          if (h0 != 0L) RknnNative.nativeReleaseDetector(h0)
          if (h1 != 0L) RknnNative.nativeReleaseDetector(h1)
          if (rec != 0L) RknnNative.nativeReleaseRecognizer(rec)
          initError = "RKNN NPU init failed (h0=$h0, h1=$h1, rec=$rec)"
          runtimeInfo = initError!!
          Log.e(TAG, runtimeInfo)
          return false
        }

        detectorHandles[0] = h0
        detectorHandles[1] = h1
        recognizerHandle = rec
        initialized = true
        initError = null
        runtimeInfo = RknnNative.nativeGetDetectorInfo(h0)
        Log.i(TAG, "RKNN dual-core NPU initialized: $runtimeInfo")
        return true
      } catch (e: Exception) {
        initError = "RKNN init exception: ${e.message}"
        runtimeInfo = initError!!
        Log.e(TAG, runtimeInfo, e)
        return false
      }
    }
  }

  fun isReady(): Boolean = initialized

  fun detect(
    slotIndex: Int,
    frame: CameraFrame,
    scoreThreshold: Float = 0.50f,
    nmsThreshold: Float = 0.40f,
  ): RknnDetectOutput {
    val handle = synchronized(lock) {
      if (!initialized || slotIndex !in detectorHandles.indices) 0L else detectorHandles[slotIndex]
    }
    if (handle == 0L) {
      return RknnDetectOutput(emptyList(), 0L)
    }

    val startMs = SystemClock.elapsedRealtime()
    val raw = RknnNative.nativeDetectFaces(
      handle = handle,
      nv21 = frame.nv21Data,
      width = frame.width,
      height = frame.height,
      scoreThreshold = scoreThreshold,
      nmsThreshold = nmsThreshold,
    )
    val elapsed = SystemClock.elapsedRealtime() - startMs

    val count = raw.size / FLOATS_PER_FACE
    if (count == 0) {
      return RknnDetectOutput(emptyList(), elapsed)
    }

    val list = ArrayList<RawRknnDetection>(count)
    for (i in 0 until count) {
      val base = i * FLOATS_PER_FACE
      val box = RectF(raw[base], raw[base + 1], raw[base + 2], raw[base + 3])
      val score = raw[base + 4]
      val kps = FloatArray(10) { k -> raw[base + 5 + k] }
      val points = List(5) { p ->
        FaceLandmarkPoint(
          name = LANDMARK_NAMES[p],
          x = kps[p * 2],
          y = kps[p * 2 + 1],
        )
      }
      list.add(RawRknnDetection(box, score, kps, points))
    }
    return RknnDetectOutput(list, elapsed)
  }

  fun extractEmbedding(
    frame: CameraFrame,
    landmarks5: FloatArray,
    captureAlignedCrop: Boolean = false,
  ): RknnEmbeddingOutput? {
    val handle = synchronized(lock) {
      if (!initialized) 0L else recognizerHandle
    }
    if (handle == 0L || landmarks5.size < 10) return null

    val alignedBuf = if (captureAlignedCrop) ByteArray(112 * 112 * 3) else null
    val startMs = SystemClock.elapsedRealtime()
    val embedding = RknnNative.nativeExtractEmbedding(
      handle = handle,
      nv21 = frame.nv21Data,
      width = frame.width,
      height = frame.height,
      kps = landmarks5,
      outAlignedRgb = alignedBuf,
    )
    val elapsed = SystemClock.elapsedRealtime() - startMs
    if (embedding == null || embedding.isEmpty()) return null

    return RknnEmbeddingOutput(
      embedding = embedding,
      alignedRgb112 = alignedBuf,
      inferenceTimeMs = elapsed,
    )
  }

  fun measureChromaSaturation(frame: CameraFrame): Float {
    if (!RknnNative.isLoaded) return 0f
    return RknnNative.nativeMeasureChromaSaturation(frame.nv21Data, frame.width, frame.height)
  }

  fun computeIrRoiStats(frame: CameraFrame, box: RectF): IrRoiStats {
    if (!RknnNative.isLoaded) return IrRoiStats(0f, 0f, 0f)
    val arr = RknnNative.nativeComputeIrRoiMetrics(
      nv21 = frame.nv21Data,
      width = frame.width,
      height = frame.height,
      x1 = box.left,
      y1 = box.top,
      x2 = box.right,
      y2 = box.bottom,
    )
    return if (arr.size >= 3) {
      IrRoiStats(meanLuma = arr[0], stdLuma = arr[1], edgeEnergy = arr[2])
    } else {
      IrRoiStats(0f, 0f, 0f)
    }
  }

  fun release() {
    slotExecutors.forEach { it.shutdownNow() }
    synchronized(lock) {
      if (!initialized) return
      for (i in detectorHandles.indices) {
        if (detectorHandles[i] != 0L) {
          RknnNative.nativeReleaseDetector(detectorHandles[i])
          detectorHandles[i] = 0L
        }
      }
      if (recognizerHandle != 0L) {
        RknnNative.nativeReleaseRecognizer(recognizerHandle)
        recognizerHandle = 0L
      }
      initialized = false
    }
  }
}
