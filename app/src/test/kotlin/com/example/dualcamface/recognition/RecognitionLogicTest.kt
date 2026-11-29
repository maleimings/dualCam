package com.example.dualcamface.recognition

import com.example.dualcamface.detection.IrRoiStats
import com.example.dualcamface.detection.LivenessStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class RecognitionLogicTest {

  @Test
  fun liveness_passesWhenRgbAndIrFacesAlignWithHealthyIrStats() {
    val rgb = NormalizedFaceBox(0.30f, 0.25f, 0.60f, 0.70f, score = 0.92f)
    val ir = NormalizedFaceBox(
      left = 0.34f,
      top = 0.26f,
      right = 0.64f,
      bottom = 0.71f,
      score = 0.88f,
      irStats = IrRoiStats(meanLuma = 115f, stdLuma = 34f, edgeEnergy = 12f),
    )
    val decision = IrLivenessVerifier.verify(rgb, IrSnapshot(1000L, listOf(ir)), nowMs = 1100L)
    assertEquals(LivenessStatus.LIVE, decision.status)
    assertTrue(decision.score >= 0.7f)
  }

  @Test
  fun liveness_blocksSpoofWhenNoIrFacePresent() {
    val rgb = NormalizedFaceBox(0.30f, 0.25f, 0.60f, 0.70f, score = 0.95f)
    val decision = IrLivenessVerifier.verify(rgb, IrSnapshot(1000L, emptyList()), nowMs = 1050L)
    assertEquals(LivenessStatus.SPOOF, decision.status)
  }

  @Test
  fun liveness_blocksSpoofWhenIrFacePositionMismatches() {
    val rgb = NormalizedFaceBox(0.10f, 0.10f, 0.30f, 0.40f, score = 0.90f)
    val ir = NormalizedFaceBox(
      left = 0.70f,
      top = 0.60f,
      right = 0.90f,
      bottom = 0.90f,
      score = 0.90f,
      irStats = IrRoiStats(100f, 25f, 10f),
    )
    val decision = IrLivenessVerifier.verify(rgb, IrSnapshot(1000L, listOf(ir)), nowMs = 1050L)
    assertEquals(LivenessStatus.SPOOF, decision.status)
  }

  @Test
  fun faceMath_l2NormalizeAndCosineSimilarity() {
    val a = FaceMath.l2Normalize(floatArrayOf(3f, 4f, 0f))
    val b = FaceMath.l2Normalize(floatArrayOf(6f, 8f, 0f))
    val c = FaceMath.l2Normalize(floatArrayOf(-4f, 3f, 0f))

    assertEquals(1.0f, FaceMath.cosineSimilarity(a, b), 1e-5f)
    assertEquals(0.0f, FaceMath.cosineSimilarity(a, c), 1e-5f)
  }
}
