package com.example.dualcamface.ui.components

import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.CornerRadius
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.DrawScope
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.drawText
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.rememberTextMeasurer
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.dualcamface.detection.CameraRole
import com.example.dualcamface.detection.DetectedFace
import com.example.dualcamface.detection.LivenessStatus
import kotlin.math.min
import kotlin.math.roundToInt

private val ColorLiveRecognized = Color(0xFF10B981) // Emerald green
private val ColorLiveUnknown = Color(0xFF22D3EE)    // Cyan
private val ColorSpoof = Color(0xFFEF4444)          // Red
private val ColorChecking = Color(0xFFF59E0B)       // Amber
private val ColorIrCamera = Color(0xFF38BDF8)       // Sky cyan

/**
 * Pixel-aligned RKNN face detection, 5-point landmark, IR liveness, and recognition overlay.
 */
@Composable
fun FaceOverlayCanvas(
  role: CameraRole,
  faces: List<DetectedFace>,
  frameWidth: Int,
  frameHeight: Int,
  showLandmarks: Boolean,
  showMetrics: Boolean,
  mirrorX: Boolean,
  modifier: Modifier = Modifier,
) {
  val textMeasurer = rememberTextMeasurer()

  Canvas(modifier = modifier.fillMaxSize()) {
    if (frameWidth <= 0 || frameHeight <= 0 || faces.isEmpty()) return@Canvas

    val scaleX = size.width / frameWidth.toFloat()
    val scaleY = size.height / frameHeight.toFloat()

    faces.forEach { face ->
      val boxColor = when {
        role == CameraRole.IR -> ColorIrCamera
        face.livenessStatus == LivenessStatus.SPOOF -> ColorSpoof
        face.livenessStatus == LivenessStatus.CHECKING -> ColorChecking
        face.isRecognized -> ColorLiveRecognized
        else -> ColorLiveUnknown
      }

      val rawLeft = face.boundingBox.left * scaleX
      val rawRight = face.boundingBox.right * scaleX
      val top = (face.boundingBox.top * scaleY).coerceIn(0f, size.height)
      val bottom = (face.boundingBox.bottom * scaleY).coerceIn(0f, size.height)

      val left = (if (mirrorX) size.width - rawRight else rawLeft).coerceIn(0f, size.width)
      val right = (if (mirrorX) size.width - rawLeft else rawRight).coerceIn(0f, size.width)
      val boxW = (right - left).coerceAtLeast(1f)
      val boxH = (bottom - top).coerceAtLeast(1f)

      // Subtle interior tint
      drawRoundRect(
        color = boxColor.copy(alpha = 0.10f),
        topLeft = Offset(left, top),
        size = Size(boxW, boxH),
        cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
      )

      // Outer border
      drawRoundRect(
        color = boxColor.copy(alpha = 0.50f),
        topLeft = Offset(left, top),
        size = Size(boxW, boxH),
        cornerRadius = CornerRadius(8.dp.toPx(), 8.dp.toPx()),
        style = Stroke(width = 1.5.dp.toPx()),
      )

      // Corner brackets
      drawCornerBrackets(
        left = left,
        top = top,
        right = right,
        bottom = bottom,
        color = boxColor,
        strokeWidth = 3.5.dp.toPx(),
      )

      // 5-point SCRFD alignment landmarks
      if (showLandmarks && face.landmarkPoints.isNotEmpty()) {
        val dotRadius = 3.4.dp.toPx()
        face.landmarkPoints.forEach { lm ->
          val rawX = lm.x * scaleX
          val x = if (mirrorX) size.width - rawX else rawX
          val y = lm.y * scaleY
          drawCircle(color = Color.White, radius = dotRadius, center = Offset(x, y))
          drawCircle(color = boxColor, radius = dotRadius * 0.65f, center = Offset(x, y))
        }
      }

      // Label pill above the bounding box
      val label = buildFaceLabel(role, face, showMetrics)
      val textColor = if (boxColor == ColorSpoof) Color.White else Color(0xFF041016)
      val measured = textMeasurer.measure(
        text = label,
        style = TextStyle(
          color = textColor,
          fontSize = 12.sp,
          fontWeight = FontWeight.Bold,
        ),
      )

      val padH = 8.dp.toPx()
      val padV = 4.dp.toPx()
      val pillW = measured.size.width + padH * 2
      val pillH = measured.size.height + padV * 2
      val pillX = left.coerceIn(4f, (size.width - pillW - 4f).coerceAtLeast(4f))
      val pillY = if (top - pillH - 6f >= 4f) top - pillH - 6f else (top + 6f)

      drawRoundRect(
        color = boxColor.copy(alpha = 0.94f),
        topLeft = Offset(pillX, pillY),
        size = Size(pillW, pillH),
        cornerRadius = CornerRadius(6.dp.toPx(), 6.dp.toPx()),
      )

      drawText(
        textLayoutResult = measured,
        topLeft = Offset(pillX + padH, pillY + padV),
      )
    }
  }
}

private fun buildFaceLabel(role: CameraRole, face: DetectedFace, showMetrics: Boolean): String {
  if (role == CameraRole.IR) {
    val conf = (face.score * 100).roundToInt()
    val luma = face.irStats?.meanLuma?.roundToInt()
    return if (showMetrics && luma != null) "IR LIVE · $conf% · Y=$luma" else "IR FACE · $conf%"
  }

  return when (face.livenessStatus) {
    LivenessStatus.SPOOF -> "SPOOF · No IR"
    LivenessStatus.CHECKING -> {
      if (face.isRecognized) "${face.recognizedName} (${(face.similarity * 100).roundToInt()}%)"
      else "Checking IR..."
    }
    LivenessStatus.LIVE, LivenessStatus.IR_ONLY -> {
      val simPct = (face.similarity * 100).roundToInt()
      when {
        face.isRecognized -> "${face.recognizedName} · $simPct% · LIVE"
        showMetrics && face.similarity > 0.01f -> "Unknown ($simPct%) · LIVE"
        else -> "Unknown · LIVE"
      }
    }
  }
}

private fun DrawScope.drawCornerBrackets(
  left: Float,
  top: Float,
  right: Float,
  bottom: Float,
  color: Color,
  strokeWidth: Float,
) {
  val bracketLen = min(right - left, bottom - top) * 0.22f
  val cap = StrokeCap.Round

  drawLine(color, Offset(left, top), Offset(left + bracketLen, top), strokeWidth, cap)
  drawLine(color, Offset(left, top), Offset(left, top + bracketLen), strokeWidth, cap)

  drawLine(color, Offset(right - bracketLen, top), Offset(right, top), strokeWidth, cap)
  drawLine(color, Offset(right, top), Offset(right, top + bracketLen), strokeWidth, cap)

  drawLine(color, Offset(left, bottom), Offset(left + bracketLen, bottom), strokeWidth, cap)
  drawLine(color, Offset(left, bottom - bracketLen), Offset(left, bottom), strokeWidth, cap)

  drawLine(color, Offset(right - bracketLen, bottom), Offset(right, bottom), strokeWidth, cap)
  drawLine(color, Offset(right, bottom - bracketLen), Offset(right, bottom), strokeWidth, cap)
}
