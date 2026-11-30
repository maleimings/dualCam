package com.example.dualcamface.ui

import android.graphics.BitmapFactory
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.BoxWithConstraints
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.systemBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material.icons.rounded.Delete
import androidx.compose.material.icons.rounded.Eco
import androidx.compose.material.icons.rounded.Flip
import androidx.compose.material.icons.rounded.Group
import androidx.compose.material.icons.rounded.Memory
import androidx.compose.material.icons.rounded.PersonAdd
import androidx.compose.material.icons.rounded.Refresh
import androidx.compose.material.icons.rounded.Security
import androidx.compose.material.icons.rounded.SwapHoriz
import androidx.compose.material.icons.rounded.Visibility
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Slider
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.example.dualcamface.recognition.EnrolledFaceProfile
import com.example.dualcamface.ui.components.CameraFeedCard
import kotlinx.coroutines.delay
import kotlin.math.roundToInt

@Composable
fun DualCamScreen(
  uiState: DualCamUiState,
  onRequestPermission: () -> Unit,
  onSelectResolution: (ResolutionPreset) -> Unit,
  onToggleIrEcoMode: () -> Unit,
  onToggleRequireIrLiveness: () -> Unit,
  onSwapRoles: () -> Unit,
  onToggleLandmarks: () -> Unit,
  onToggleMirror: () -> Unit,
  onOpenEnrollDialog: () -> Unit,
  onDismissEnrollDialog: () -> Unit,
  onConfirmEnroll: (String) -> Unit,
  onOpenProfilesDialog: () -> Unit,
  onDismissProfilesDialog: () -> Unit,
  onDeleteProfile: (String) -> Unit,
  onClearAllProfiles: () -> Unit,
  onUpdateMatchThreshold: (Float) -> Unit,
  onClearToast: () -> Unit,
  onRestartAll: () -> Unit,
  onRestartSlot: (Int) -> Unit,
  onAttachSurface: (Int, android.graphics.SurfaceTexture) -> Unit,
  onDetachSurface: (Int, android.graphics.SurfaceTexture) -> Unit,
) {
  LaunchedEffect(uiState.toastMessage) {
    if (uiState.toastMessage != null) {
      delay(3000L)
      onClearToast()
    }
  }

  Box(
    modifier = Modifier
      .fillMaxSize()
      .background(Color(0xFF060B14))
      .systemBarsPadding(),
  ) {
    Column(
      modifier = Modifier
        .fillMaxSize()
        .padding(horizontal = 14.dp, vertical = 10.dp),
    ) {
      TopControlBar(
        uiState = uiState,
        onSelectResolution = onSelectResolution,
        onToggleIrEcoMode = onToggleIrEcoMode,
        onToggleRequireIrLiveness = onToggleRequireIrLiveness,
        onSwapRoles = onSwapRoles,
        onToggleLandmarks = onToggleLandmarks,
        onToggleMirror = onToggleMirror,
        onOpenEnrollDialog = onOpenEnrollDialog,
        onOpenProfilesDialog = onOpenProfilesDialog,
        onRestartAll = onRestartAll,
      )

      Spacer(Modifier.height(10.dp))

      if (!uiState.hasCameraPermission) {
        PermissionPrompt(onRequestPermission = onRequestPermission)
      } else {
        BoxWithConstraints(modifier = Modifier.weight(1f).fillMaxWidth()) {
          val isLandscape = maxWidth >= maxHeight
          if (isLandscape) {
            Row(
              modifier = Modifier.fillMaxSize(),
              horizontalArrangement = Arrangement.spacedBy(12.dp),
            ) {
              uiState.slots.forEachIndexed { idx, slot ->
                CameraFeedCard(
                  slot = slot,
                  showLandmarks = uiState.showLandmarks,
                  showMetrics = uiState.showMetrics,
                  mirrorPreview = uiState.mirrorPreview,
                  onSurfaceAvailable = { onAttachSurface(idx, it) },
                  onSurfaceDestroyed = { onDetachSurface(idx, it) },
                  onRetry = { onRestartSlot(idx) },
                  modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight(),
                )
              }
            }
          } else {
            Column(
              modifier = Modifier.fillMaxSize(),
              verticalArrangement = Arrangement.spacedBy(10.dp),
            ) {
              uiState.slots.forEachIndexed { idx, slot ->
                CameraFeedCard(
                  slot = slot,
                  showLandmarks = uiState.showLandmarks,
                  showMetrics = uiState.showMetrics,
                  mirrorPreview = uiState.mirrorPreview,
                  onSurfaceAvailable = { onAttachSurface(idx, it) },
                  onSurfaceDestroyed = { onDetachSurface(idx, it) },
                  onRetry = { onRestartSlot(idx) },
                  modifier = Modifier
                    .weight(1f)
                    .fillMaxWidth(),
                )
              }
            }
          }
        }
      }
    }

    // Floating toast notification
    uiState.toastMessage?.let { msg ->
      Surface(
        shape = RoundedCornerShape(12.dp),
        color = Color(0xE60E7490),
        modifier = Modifier
          .align(Alignment.BottomCenter)
          .padding(bottom = 24.dp),
      ) {
        Text(
          text = msg,
          color = Color.White,
          fontWeight = FontWeight.SemiBold,
          fontSize = 13.sp,
          modifier = Modifier.padding(horizontal = 18.dp, vertical = 10.dp),
        )
      }
    }
  }

  uiState.enrollDialogDraft?.let { draft ->
    EnrollFaceDialog(
      draft = draft,
      onDismiss = onDismissEnrollDialog,
      onConfirm = onConfirmEnroll,
    )
  }

  if (uiState.showProfilesDialog) {
    EnrolledFacesDialog(
      profiles = uiState.enrolledProfiles,
      matchThreshold = uiState.matchThreshold,
      onUpdateThreshold = onUpdateMatchThreshold,
      onDelete = onDeleteProfile,
      onClearAll = onClearAllProfiles,
      onDismiss = onDismissProfilesDialog,
    )
  }
}

@Composable
private fun TopControlBar(
  uiState: DualCamUiState,
  onSelectResolution: (ResolutionPreset) -> Unit,
  onToggleIrEcoMode: () -> Unit,
  onToggleRequireIrLiveness: () -> Unit,
  onSwapRoles: () -> Unit,
  onToggleLandmarks: () -> Unit,
  onToggleMirror: () -> Unit,
  onOpenEnrollDialog: () -> Unit,
  onOpenProfilesDialog: () -> Unit,
  onRestartAll: () -> Unit,
) {
  Surface(
    shape = RoundedCornerShape(14.dp),
    color = Color(0xFF0F172A),
    modifier = Modifier.fillMaxWidth(),
  ) {
    Column(
      modifier = Modifier
        .fillMaxWidth()
        .padding(horizontal = 14.dp, vertical = 10.dp),
    ) {
      Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween,
      ) {
        // Title & RKNN NPU badge
        Row(verticalAlignment = Alignment.CenterVertically, modifier = Modifier.weight(1f)) {
          Icon(
            imageVector = Icons.Rounded.Memory,
            contentDescription = null,
            tint = if (uiState.rknnReady) Color(0xFF34D399) else Color(0xFFF59E0B),
            modifier = Modifier.size(24.dp),
          )
          Spacer(Modifier.width(10.dp))
          Column {
            Row(verticalAlignment = Alignment.CenterVertically) {
              Text(
                text = "DualCam RKNN Face ID",
                color = Color.White,
                fontWeight = FontWeight.Bold,
                fontSize = 16.sp,
              )
              Spacer(Modifier.width(8.dp))
              Surface(
                shape = RoundedCornerShape(6.dp),
                color = if (uiState.rknnReady) Color(0x3310B981) else Color(0x33F59E0B),
              ) {
                Text(
                  text = if (uiState.rknnReady) "RK3576 NPU" else "INIT NPU",
                  color = if (uiState.rknnReady) Color(0xFF34D399) else Color(0xFFFBBF24),
                  fontWeight = FontWeight.Bold,
                  fontSize = 10.sp,
                  modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp),
                )
              }
            }
            Text(
              text = "${uiState.rknnStatus} · ${uiState.activeStreamingCount}/2 Cams · ${uiState.enrolledProfiles.size} Enrolled",
              color = Color(0xFF94A3B8),
              fontSize = 11.sp,
            )
          }
        }

        // Primary actions: Enroll & Faces DB
        Row(
          verticalAlignment = Alignment.CenterVertically,
          horizontalArrangement = Arrangement.spacedBy(8.dp),
        ) {
          Button(
            onClick = onOpenEnrollDialog,
            colors = ButtonDefaults.buttonColors(
              containerColor = if (uiState.canEnrollNow) Color(0xFF06B6D4) else Color(0xFF334155),
              contentColor = if (uiState.canEnrollNow) Color(0xFF041016) else Color(0xFF94A3B8),
            ),
            shape = RoundedCornerShape(10.dp),
          ) {
            Icon(
              imageVector = Icons.Rounded.PersonAdd,
              contentDescription = null,
              modifier = Modifier.size(17.dp),
            )
            Spacer(Modifier.width(6.dp))
            Text("Enroll", fontWeight = FontWeight.Bold, fontSize = 12.sp)
          }

          ControlChip(
            label = "Faces (${uiState.enrolledProfiles.size})",
            selected = uiState.enrolledProfiles.isNotEmpty(),
            icon = Icons.Rounded.Group,
            onClick = onOpenProfilesDialog,
          )

          IconButton(onClick = onRestartAll) {
            Icon(
              imageVector = Icons.Rounded.Refresh,
              contentDescription = "Restart Cameras",
              tint = Color(0xFFCBD5E1),
            )
          }
        }
      }

      Spacer(Modifier.height(6.dp))

      // Secondary toggle controls strip (scrollable so it fits any width cleanly)
      Row(
        modifier = Modifier
          .fillMaxWidth()
          .horizontalScroll(rememberScrollState()),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalAlignment = Alignment.CenterVertically,
      ) {
        ControlChip(
          label = if (uiState.irEcoMode) "IR Eco (Cool)" else "IR Always On",
          selected = uiState.irEcoMode,
          icon = Icons.Rounded.Eco,
          onClick = onToggleIrEcoMode,
        )

        ControlChip(
          label = if (uiState.requireIrLiveness) "IR Guard ON" else "IR Guard OFF",
          selected = uiState.requireIrLiveness,
          icon = Icons.Rounded.Security,
          onClick = onToggleRequireIrLiveness,
        )

        ControlChip(
          label = "Swap IR/RGB",
          selected = false,
          icon = Icons.Rounded.SwapHoriz,
          onClick = onSwapRoles,
        )

        val nextPreset = if (uiState.resolutionPreset == ResolutionPreset.VGA) {
          ResolutionPreset.HD
        } else {
          ResolutionPreset.VGA
        }
        ControlChip(
          label = uiState.resolutionPreset.label,
          selected = uiState.resolutionPreset == ResolutionPreset.HD,
          icon = Icons.Rounded.CameraAlt,
          onClick = { onSelectResolution(nextPreset) },
        )

        ControlChip(
          label = "5-Pt Landmarks",
          selected = uiState.showLandmarks,
          icon = Icons.Rounded.Visibility,
          onClick = onToggleLandmarks,
        )

        ControlChip(
          label = "Mirror",
          selected = uiState.mirrorPreview,
          icon = Icons.Rounded.Flip,
          onClick = onToggleMirror,
        )
      }
    }
  }
}

@Composable
private fun EnrollFaceDialog(
  draft: EnrollmentDraft,
  onDismiss: () -> Unit,
  onConfirm: (String) -> Unit,
) {
  var name by remember { mutableStateOf("") }
  val bitmap = remember(draft.thumbnailPngBytes) {
    draft.thumbnailPngBytes?.let { bytes ->
      BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.asImageBitmap()
    }
  }

  AlertDialog(
    onDismissRequest = onDismiss,
    containerColor = Color(0xFF0F172A),
    title = {
      Text("Enroll Face on RKNN NPU", color = Color.White, fontWeight = FontWeight.Bold)
    },
    text = {
      Column(horizontalAlignment = Alignment.CenterHorizontally) {
        if (bitmap != null) {
          Image(
            bitmap = bitmap,
            contentDescription = "Aligned 112x112 face",
            contentScale = ContentScale.Crop,
            modifier = Modifier
              .size(112.dp)
              .clip(RoundedCornerShape(14.dp))
              .border(2.dp, Color(0xFF22D3EE), RoundedCornerShape(14.dp)),
          )
          Spacer(Modifier.height(8.dp))
        }
        Text(
          text = if (draft.livenessVerified) {
            "IR Liveness Verified · 512-D ArcFace Embedding Ready"
          } else {
            "512-D ArcFace Embedding Ready (IR Guard Off)"
          },
          color = Color(0xFF34D399),
          fontSize = 12.sp,
        )
        Spacer(Modifier.height(12.dp))
        OutlinedTextField(
          value = name,
          onValueChange = { name = it },
          label = { Text("Person Name") },
          placeholder = { Text("e.g. Randy") },
          singleLine = true,
          modifier = Modifier.fillMaxWidth(),
        )
      }
    },
    confirmButton = {
      Button(
        onClick = { onConfirm(name) },
        enabled = name.trim().isNotEmpty(),
      ) {
        Text("Save Face")
      }
    },
    dismissButton = {
      TextButton(onClick = onDismiss) {
        Text("Cancel")
      }
    },
  )
}

@Composable
private fun EnrolledFacesDialog(
  profiles: List<EnrolledFaceProfile>,
  matchThreshold: Float,
  onUpdateThreshold: (Float) -> Unit,
  onDelete: (String) -> Unit,
  onClearAll: () -> Unit,
  onDismiss: () -> Unit,
) {
  AlertDialog(
    onDismissRequest = onDismiss,
    containerColor = Color(0xFF0F172A),
    title = {
      Text("Enrolled Faces (${profiles.size})", color = Color.White, fontWeight = FontWeight.Bold)
    },
    text = {
      Column(modifier = Modifier.fillMaxWidth()) {
        Text(
          text = "ArcFace Match Threshold: ${(matchThreshold * 100).roundToInt()}%",
          color = Color(0xFFCBD5E1),
          fontSize = 12.sp,
        )
        Slider(
          value = matchThreshold,
          onValueChange = onUpdateThreshold,
          valueRange = 0.28f..0.68f,
        )
        Spacer(Modifier.height(8.dp))

        if (profiles.isEmpty()) {
          Text(
            text = "No faces enrolled yet. Look at both cameras and tap Enroll.",
            color = Color(0xFF94A3B8),
            fontSize = 13.sp,
          )
        } else {
          LazyColumn(
            modifier = Modifier
              .fillMaxWidth()
              .height(220.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp),
          ) {
            items(profiles, key = { it.id }) { profile ->
              val thumb = remember(profile.thumbnailPngBytes) {
                profile.thumbnailPngBytes?.let { bytes ->
                  BitmapFactory.decodeByteArray(bytes, 0, bytes.size)?.asImageBitmap()
                }
              }
              Surface(
                shape = RoundedCornerShape(10.dp),
                color = Color(0xFF1E293B),
                modifier = Modifier.fillMaxWidth(),
              ) {
                Row(
                  modifier = Modifier
                    .fillMaxWidth()
                    .padding(10.dp),
                  verticalAlignment = Alignment.CenterVertically,
                  horizontalArrangement = Arrangement.SpaceBetween,
                ) {
                  Row(verticalAlignment = Alignment.CenterVertically) {
                    if (thumb != null) {
                      Image(
                        bitmap = thumb,
                        contentDescription = profile.name,
                        modifier = Modifier
                          .size(44.dp)
                          .clip(RoundedCornerShape(8.dp)),
                      )
                      Spacer(Modifier.width(10.dp))
                    }
                    Column {
                      Text(
                        text = profile.name,
                        color = Color.White,
                        fontWeight = FontWeight.SemiBold,
                        fontSize = 14.sp,
                      )
                      Text(
                        text = "${profile.sampleCount} embedding sample${if (profile.sampleCount == 1) "" else "s"}",
                        color = Color(0xFF94A3B8),
                        fontSize = 11.sp,
                      )
                    }
                  }
                  IconButton(onClick = { onDelete(profile.id) }) {
                    Icon(
                      imageVector = Icons.Rounded.Delete,
                      contentDescription = "Delete ${profile.name}",
                      tint = Color(0xFFF87171),
                    )
                  }
                }
              }
            }
          }
        }
      }
    },
    confirmButton = {
      Button(onClick = onDismiss) {
        Text("Done")
      }
    },
    dismissButton = {
      if (profiles.isNotEmpty()) {
        TextButton(onClick = onClearAll) {
          Text("Clear All", color = Color(0xFFF87171))
        }
      }
    },
  )
}

@Composable
private fun ControlChip(
  label: String,
  selected: Boolean,
  icon: ImageVector,
  onClick: () -> Unit,
) {
  FilterChip(
    selected = selected,
    onClick = onClick,
    label = {
      Text(
        text = label,
        fontSize = 12.sp,
        fontWeight = FontWeight.Medium,
      )
    },
    leadingIcon = {
      Icon(
        imageVector = icon,
        contentDescription = null,
        modifier = Modifier.size(16.dp),
      )
    },
    colors = FilterChipDefaults.filterChipColors(
      containerColor = Color(0xFF1E293B),
      labelColor = Color(0xFFCBD5E1),
      iconColor = Color(0xFF94A3B8),
      selectedContainerColor = Color(0xFF0E7490),
      selectedLabelColor = Color.White,
      selectedLeadingIconColor = Color.White,
    ),
    border = FilterChipDefaults.filterChipBorder(
      enabled = true,
      selected = selected,
      borderColor = Color(0xFF334155),
      selectedBorderColor = Color(0xFF22D3EE),
    ),
  )
}

@Composable
private fun PermissionPrompt(onRequestPermission: () -> Unit) {
  Surface(
    shape = RoundedCornerShape(16.dp),
    color = Color(0xFF0F172A),
    modifier = Modifier.fillMaxSize(),
  ) {
    Column(
      modifier = Modifier
        .fillMaxSize()
        .padding(32.dp),
      horizontalAlignment = Alignment.CenterHorizontally,
      verticalArrangement = Arrangement.Center,
    ) {
      Icon(
        imageVector = Icons.Rounded.CameraAlt,
        contentDescription = null,
        tint = Color(0xFF22D3EE),
        modifier = Modifier.size(56.dp),
      )
      Spacer(Modifier.height(16.dp))
      Text(
        text = "Camera Permission Required",
        color = Color.White,
        style = MaterialTheme.typography.headlineSmall,
        fontWeight = FontWeight.Bold,
      )
      Spacer(Modifier.height(8.dp))
      Text(
        text = "Grant access to stream both RGB and IR USB cameras with RK3576 RKNN NPU face recognition.",
        color = Color(0xFF94A3B8),
        style = MaterialTheme.typography.bodyMedium,
      )
      Spacer(Modifier.height(24.dp))
      Button(onClick = onRequestPermission) {
        Text("Grant Camera Permission")
      }
    }
  }
}
