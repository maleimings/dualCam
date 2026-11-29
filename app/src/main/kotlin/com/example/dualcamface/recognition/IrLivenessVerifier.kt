package com.example.dualcamface.recognition

import com.example.dualcamface.detection.IrRoiStats
import com.example.dualcamface.detection.LivenessStatus
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

data class NormalizedFaceBox(
  val left: Float,
  val top: Float,
  val right: Float,
  val bottom: Float,
  val score: Float,
  val irStats: IrRoiStats? = null,
) {
  val centerX: Float get() = (left + right) * 0.5f
  val centerY: Float get() = (top + bottom) * 0.5f
  val width: Float get() = (right - left).coerceAtLeast(1e-4f)
  val height: Float get() = (bottom - top).coerceAtLeast(1e-4f)
}

data class IrSnapshot(
  val timestampMs: Long,
  val faces: List<NormalizedFaceBox>,
)

data class LivenessDecision(
  val status: LivenessStatus,
  val score: Float,
  val reason: String,
)

/**
 * Dual-camera RGB + IR binocular liveness (anti-spoofing) verifier.
 *
 * A real human face in front of the binocular RGB+IR USB module appears simultaneously in both
 * the RGB and 850nm/940nm IR streams with consistent parallax geometry and healthy IR luminance.
 * Phone/tablet screens emit no near-IR light (missing in IR) and printed photos exhibit poor IR
 * face structure/reflectance.
 */
object IrLivenessVerifier {
  const val MAX_IR_STALENESS_MS = 700L
  private const val MAX_CENTER_DX = 0.36f
  private const val MAX_CENTER_DY = 0.28f
  private const val MIN_SIZE_RATIO = 0.42f
  private const val MAX_SIZE_RATIO = 2.35f

  fun verify(
    rgbFace: NormalizedFaceBox,
    irSnapshot: IrSnapshot?,
    nowMs: Long,
  ): LivenessDecision {
    if (irSnapshot == null || (nowMs - irSnapshot.timestampMs) > MAX_IR_STALENESS_MS) {
      return LivenessDecision(
        status = LivenessStatus.CHECKING,
        score = 0f,
        reason = "Waiting for IR camera",
      )
    }

    if (irSnapshot.faces.isEmpty()) {
      return LivenessDecision(
        status = LivenessStatus.SPOOF,
        score = 0.05f,
        reason = "No IR face (screen/photo spoof)",
      )
    }

    // Find best geometrically consistent IR face candidate
    var bestScore = -1f
    var bestCandidate: NormalizedFaceBox? = null
    var bestDx = 1f
    var bestDy = 1f

    for (irFace in irSnapshot.faces) {
      val dx = abs(rgbFace.centerX - irFace.centerX)
      val dy = abs(rgbFace.centerY - irFace.centerY)
      val wRatio = irFace.width / rgbFace.width
      val hRatio = irFace.height / rgbFace.height

      if (dx > MAX_CENTER_DX || dy > MAX_CENTER_DY) continue
      if (wRatio !in MIN_SIZE_RATIO..MAX_SIZE_RATIO) continue
      if (hRatio !in MIN_SIZE_RATIO..MAX_SIZE_RATIO) continue

      val geomScore = 1f - 0.5f * ((dx / MAX_CENTER_DX) + (dy / MAX_CENTER_DY))
      val sizeConsistency = min(wRatio, 1f / wRatio) * 0.5f + min(hRatio, 1f / hRatio) * 0.5f
      val combined = (0.45f * irFace.score) + (0.35f * geomScore) + (0.20f * sizeConsistency)
      if (combined > bestScore) {
        bestScore = combined
        bestCandidate = irFace
        bestDx = dx
        bestDy = dy
      }
    }

    if (bestCandidate == null) {
      return LivenessDecision(
        status = LivenessStatus.SPOOF,
        score = 0.12f,
        reason = "IR position mismatch",
      )
    }

    // Optional IR illumination / texture sanity check
    val stats = bestCandidate.irStats
    if (stats != null) {
      if (stats.meanLuma < 14f) {
        return LivenessDecision(
          status = LivenessStatus.SPOOF,
          score = 0.18f,
          reason = "IR region too dark",
        )
      }
      if (stats.stdLuma < 5.0f) {
        return LivenessDecision(
          status = LivenessStatus.SPOOF,
          score = 0.22f,
          reason = "Flat IR reflectance",
        )
      }
    }

    val finalScore = max(0f, min(1f, bestScore))
    return if (finalScore >= 0.45f && bestCandidate.score >= 0.45f) {
      LivenessDecision(
        status = LivenessStatus.LIVE,
        score = finalScore,
        reason = "IR verified (Δx=${(bestDx * 100).toInt()}% Δy=${(bestDy * 100).toInt()}%)",
      )
    } else {
      LivenessDecision(
        status = LivenessStatus.SPOOF,
        score = finalScore,
        reason = "Low IR confidence (${(finalScore * 100).toInt()}%)",
      )
    }
  }
}
