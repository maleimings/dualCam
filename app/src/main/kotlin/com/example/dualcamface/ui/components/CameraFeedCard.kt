package com.example.dualcamface.ui.components

import android.graphics.SurfaceTexture
import android.view.TextureView
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.Face
import androidx.compose.material.icons.rounded.GppBad
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.VerifiedUser
import androidx.compose.material.icons.rounded.VideocamOff
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import com.example.dualcamface.camera.CameraStatus
import com.example.dualcamface.detection.CameraRole
import com.example.dualcamface.detection.LivenessStatus
import com.example.dualcamface.ui.CameraSlotUiState
import kotlin.math.roundToInt

@Composable
fun CameraFeedCard(
  slot: CameraSlotUiState,
  showLandmarks: Boolean,
  showMetrics: Boolean,
  mirrorPreview: Boolean,
  onSurfaceAvailable: (SurfaceTexture) -> Unit,
  onSurfaceDestroyed: (SurfaceTexture) -> Unit,
  onRetry: () -> Unit,
  modifier: Modifier = Modifier,
) {
  val accentColor = if (slot.role == CameraRole.IR) Color(0xFF38BDF8) else Color(0xFF34D399)
  val aspectRatio = if (slot.frameWidth > 0 && slot.frameHeight > 0) {
    slot.frameWidth.toFloat() / slot.frameHeight.toFloat()
  } else {
    4f / 3f
  }

  val hasFaces = slot.faces.isNotEmpty()
  val hasSpoof = slot.role == CameraRole.RGB && slot.faces.any { it.livenessStatus == LivenessStatus.SPOOF }
  val hasRecognized = slot.role == CameraRole.RGB && slot.faces.any { it.isRecognized }

  val borderColor = when {
    hasSpoof -> Color(0xFFEF4444)
    hasRecognized -> Color(0xFF10B981)
    hasFaces -> accentColor
    slot.status == CameraStatus.ERROR -> Color(0xFFEF4444)
    else -> Color(0xFF1F2937)
  }

  Surface(
    modifier = modifier
      .clip(RoundedCornerShape(16.dp))
      .border(
        width = if (hasFaces || hasSpoof) 2.dp else 1.dp,
        color = borderColor,
        shape = RoundedCornerShape(16.dp),
      ),
    color = Color(0xFF0F172A),
  ) {
    Box(modifier = Modifier.fillMaxSize()) {
      // Aspect-ratio-locked preview + overlay container so coordinates match 1:1
      Box(
        modifier = Modifier
          .align(Alignment.Center)
          .fillMaxSize(),
        contentAlignment = Alignment.Center,
      ) {
        Box(
          modifier = Modifier
            .aspectRatio(aspectRatio, matchHeightConstraintsFirst = false)
            .fillMaxSize()
            .background(Color.Black),
        ) {
          AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
              TextureView(ctx).apply {
                isOpaque = true
                surfaceTextureListener = object : TextureView.SurfaceTextureListener {
                  override fun onSurfaceTextureAvailable(
                    surface: SurfaceTexture,
                    width: Int,
                    height: Int,
                  ) {
                    onSurfaceAvailable(surface)
                  }

                  override fun onSurfaceTextureSizeChanged(
                    surface: SurfaceTexture,
                    width: Int,
                    height: Int,
                  ) = Unit

                  override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
                    onSurfaceDestroyed(surface)
                    return true
                  }

                  override fun onSurfaceTextureUpdated(surface: SurfaceTexture) = Unit
                }
              }
            },
            update = { textureView ->
              textureView.scaleX = if (mirrorPreview) -1f else 1f
            },
          )

          FaceOverlayCanvas(
            role = slot.role,
            faces = slot.faces,
            frameWidth = slot.frameWidth,
            frameHeight = slot.frameHeight,
            showLandmarks = showLandmarks,
            showMetrics = showMetrics,
            mirrorX = mirrorPreview,
          )
        }
      }

      if (slot.status != CameraStatus.STREAMING) {
        StatusOverlay(slot = slot, accentColor = accentColor, onRetry = onRetry)
      }

      // Top HUD bar
      Row(
        modifier = Modifier
          .align(Alignment.TopStart)
          .fillMaxWidth()
          .background(Color(0xC2090D16))
          .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        Row(
          verticalAlignment = Alignment.CenterVertically,
          modifier = Modifier.weight(1f),
        ) {
          val dotColor = when (slot.status) {
            CameraStatus.STREAMING -> Color(0xFF22C55E)
            CameraStatus.OPENING -> Color(0xFFF59E0B)
            CameraStatus.ERROR -> Color(0xFFEF4444)
            CameraStatus.DISCONNECTED, CameraStatus.IDLE -> Color(0xFF64748B)
          }
          Box(
            modifier = Modifier
              .size(9.dp)
              .clip(CircleShape)
              .background(dotColor),
          )
          Spacer(Modifier.width(8.dp))

          // Role pill (IR / RGB)
          Surface(
            shape = RoundedCornerShape(6.dp),
            color = accentColor.copy(alpha = 0.22f),
          ) {
            Text(
              text = slot.role.label,
              color = accentColor,
              fontWeight = FontWeight.ExtraBold,
              fontSize = 11.sp,
              modifier = Modifier.padding(horizontal = 7.dp, vertical = 2.dp),
            )
          }
          Spacer(Modifier.width(8.dp))

          Column {
            Text(
              text = slot.displayName,
              color = Color.White,
              fontWeight = FontWeight.SemiBold,
              fontSize = 14.sp,
              maxLines = 1,
              overflow = TextOverflow.Ellipsis,
            )
            val telemetry = if (slot.status == CameraStatus.STREAMING) {
              val npuStr = if (slot.role == CameraRole.RGB && slot.recognitionTimeMs > 0L) {
                "NPU Det ${slot.detectionTimeMs}ms · Rec ${slot.recognitionTimeMs}ms"
              } else {
                "NPU Det ${slot.detectionTimeMs}ms"
              }
              "${slot.frameWidth}×${slot.frameHeight} · ${slot.previewFps.roundToInt()} fps · $npuStr"
            } else {
              slot.statusMessage ?: slot.status.name
            }
            Text(
              text = telemetry,
              color = Color(0xFF94A3B8),
              fontFamily = FontFamily.Monospace,
              fontSize = 11.sp,
              maxLines = 1,
              overflow = TextOverflow.Ellipsis,
            )
          }
        }

        Spacer(Modifier.width(8.dp))

        // Right status badge
        val primary = slot.faces.firstOrNull()
        val badgeColor = when {
          hasSpoof -> Color(0xFFEF4444)
          hasRecognized -> Color(0xFF10B981)
          hasFaces -> accentColor
          else -> Color(0xFF1E293B)
        }
        val badgeContentColor = when {
          hasSpoof -> Color.White
          hasFaces -> Color(0xFF041016)
          else -> Color(0xFFCBD5E1)
        }
        val badgeIcon = when {
          hasSpoof -> Icons.Rounded.GppBad
          hasRecognized -> Icons.Rounded.VerifiedUser
          else -> Icons.Rounded.Face
        }
        val badgeText = when {
          hasSpoof -> "SPOOF"
          hasRecognized -> primary?.recognizedName ?: "MATCH"
          slot.faces.size == 1 -> if (slot.role == CameraRole.IR) "IR LIVE" else "1 FACE"
          slot.faces.size > 1 -> "${slot.faces.size} FACES"
          else -> "NO FACE"
        }

        Surface(
          shape = RoundedCornerShape(999.dp),
          color = badgeColor,
        ) {
          Row(
            modifier = Modifier.padding(horizontal = 11.dp, vertical = 5.dp),
            verticalAlignment = Alignment.CenterVertically,
          ) {
            Icon(
              imageVector = badgeIcon,
              contentDescription = null,
              tint = badgeContentColor,
              modifier = Modifier.size(15.dp),
            )
            Spacer(Modifier.width(5.dp))
            Text(
              text = badgeText,
              color = badgeContentColor,
              fontWeight = FontWeight.Bold,
              fontSize = 11.sp,
              maxLines = 1,
            )
          }
        }
      }

      // Bottom telemetry strip
      if (showMetrics && hasFaces) {
        val primary = slot.faces.first()
        val stripColor = when {
          slot.role == CameraRole.RGB && primary.livenessStatus == LivenessStatus.SPOOF -> Color(0xFFF87171)
          slot.role == CameraRole.RGB && primary.isRecognized -> Color(0xFF34D399)
          else -> accentColor
        }
        val detailLine = if (slot.role == CameraRole.IR) {
          val stats = primary.irStats
          if (stats != null) {
            "IR NPU Core 0  |  Conf ${(primary.score * 100).roundToInt()}%  |  Luma ${stats.meanLuma.roundToInt()}  |  Contrast σ=${stats.stdLuma.roundToInt()}  |  Edge ${stats.edgeEnergy.roundToInt()}"
          } else {
            "IR NPU Core 0  |  Conf ${(primary.score * 100).roundToInt()}%"
          }
        } else {
          val idSummary = when {
            primary.livenessStatus == LivenessStatus.SPOOF -> "SPOOF BLOCKED (${primary.livenessReason})"
            primary.isRecognized -> "ID: ${primary.recognizedName} (${(primary.similarity * 100).roundToInt()}%)  |  ${primary.livenessReason}"
            primary.livenessStatus == LivenessStatus.LIVE -> "LIVE · Unknown (best ${(primary.similarity * 100).roundToInt()}%)  |  ${primary.livenessReason}"
            else -> "${primary.livenessStatus.label}  |  ${primary.livenessReason}"
          }
          "RGB NPU Core 1 + ArcFace  |  $idSummary"
        }

        Row(
          modifier = Modifier
            .align(Alignment.BottomStart)
            .fillMaxWidth()
            .background(Color(0xCC090D16))
            .padding(horizontal = 12.dp, vertical = 7.dp),
          verticalAlignment = Alignment.CenterVertically,
        ) {
          Text(
            text = detailLine,
            color = stripColor,
            fontFamily = FontFamily.Monospace,
            fontSize = 11.sp,
            maxLines = 1,
            overflow = TextOverflow.Ellipsis,
          )
        }
      }
    }
  }
}

@Composable
private fun StatusOverlay(
  slot: CameraSlotUiState,
  accentColor: Color,
  onRetry: () -> Unit,
) {
  Box(
    modifier = Modifier
      .fillMaxSize()
      .background(Color(0xD90B1120)),
    contentAlignment = Alignment.Center,
  ) {
    Column(
      horizontalAlignment = Alignment.CenterHorizontally,
      verticalArrangement = Arrangement.Center,
      modifier = Modifier.padding(24.dp),
    ) {
      if (slot.status == CameraStatus.OPENING) {
        CircularProgressIndicator(
          color = accentColor,
          strokeWidth = 3.dp,
          modifier = Modifier.size(36.dp),
        )
      } else {
        Icon(
          imageVector = Icons.Rounded.VideocamOff,
          contentDescription = null,
          tint = Color(0xFF64748B),
          modifier = Modifier.size(44.dp),
        )
      }
      Spacer(Modifier.height(12.dp))
      Text(
        text = slot.statusMessage ?: "Camera unavailable",
        color = Color(0xFFE2E8F0),
        style = MaterialTheme.typography.bodyMedium,
      )
      if (slot.status == CameraStatus.ERROR || slot.status == CameraStatus.DISCONNECTED) {
        Spacer(Modifier.height(14.dp))
        FilledTonalButton(
          onClick = onRetry,
          colors = ButtonDefaults.filledTonalButtonColors(
            containerColor = accentColor.copy(alpha = 0.2f),
            contentColor = accentColor,
          ),
        ) {
          Icon(
            imageVector = Icons.Rounded.Refresh,
            contentDescription = null,
            modifier = Modifier.size(18.dp),
          )
          Spacer(Modifier.width(6.dp))
          Text("Retry Camera")
        }
      }
    }
  }
}
