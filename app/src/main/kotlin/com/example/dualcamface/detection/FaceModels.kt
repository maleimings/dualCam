package com.example.dualcamface.detection

import android.graphics.RectF

enum class CameraRole(val label: String) {
  IR("IR"),
  RGB("RGB"),
}

enum class LivenessStatus(val label: String) {
  LIVE("LIVE"),
  SPOOF("SPOOF"),
  CHECKING("CHECKING"),
  IR_ONLY("IR"),
}

data class FaceLandmarkPoint(
  val name: String,
  val x: Float,
  val y: Float,
)

data class IrRoiStats(
  val meanLuma: Float,
  val stdLuma: Float,
  val edgeEnergy: Float,
)

data class DetectedFace(
  val boundingBox: RectF,
  val score: Float,
  /** 5-point landmarks flattened as [lx, ly, rx, ry, nx, ny, mlx, mly, mrx, mry] */
  val landmarks5: FloatArray,
  val landmarkPoints: List<FaceLandmarkPoint>,
  val livenessStatus: LivenessStatus = LivenessStatus.CHECKING,
  val livenessScore: Float = 0f,
  val livenessReason: String = "",
  val recognizedName: String? = null,
  val similarity: Float = 0f,
  val irStats: IrRoiStats? = null,
) {
  val isRecognized: Boolean
    get() = recognizedName != null
}

data class FaceDetectionResult(
  val faces: List<DetectedFace>,
  val imageWidth: Int,
  val imageHeight: Int,
  val detectionTimeMs: Long,
  val recognitionTimeMs: Long = 0L,
)
