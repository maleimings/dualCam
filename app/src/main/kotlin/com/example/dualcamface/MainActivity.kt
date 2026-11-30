package com.example.dualcamface

import android.Manifest
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.WindowManager
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.activity.result.contract.ActivityResultContracts
import androidx.activity.viewModels
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.collectAsStateWithLifecycle
import com.example.dualcamface.ui.DualCamScreen
import com.example.dualcamface.ui.DualCamViewModel
import com.example.dualcamface.ui.theme.DualCamFaceTheme

class MainActivity : ComponentActivity() {

  private val viewModel: DualCamViewModel by viewModels()

  private val permissionLauncher = registerForActivityResult(
    ActivityResultContracts.RequestPermission(),
  ) { granted ->
    viewModel.onPermissionResult(granted)
  }

  override fun onCreate(savedInstanceState: Bundle?) {
    super.onCreate(savedInstanceState)

    window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
    enableEdgeToEdge(
      statusBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
      navigationBarStyle = SystemBarStyle.dark(android.graphics.Color.TRANSPARENT),
    )

    val granted = hasCameraPermission()
    viewModel.onPermissionResult(granted)
    if (!granted) {
      permissionLauncher.launch(Manifest.permission.CAMERA)
    }

    setContent {
      val uiState by viewModel.uiState.collectAsStateWithLifecycle()
      DualCamFaceTheme {
        Surface(
          modifier = Modifier.fillMaxSize(),
          color = MaterialTheme.colorScheme.background,
        ) {
          DualCamScreen(
            uiState = uiState,
            onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
            onSelectResolution = viewModel::selectResolution,
            onToggleIrEcoMode = viewModel::toggleIrEcoMode,
            onToggleRequireIrLiveness = viewModel::toggleRequireIrLiveness,
            onSwapRoles = viewModel::swapCameraRoles,
            onToggleLandmarks = viewModel::toggleLandmarks,
            onToggleMirror = viewModel::toggleMirror,
            onOpenEnrollDialog = viewModel::openEnrollDialog,
            onDismissEnrollDialog = viewModel::dismissEnrollDialog,
            onConfirmEnroll = viewModel::confirmEnroll,
            onOpenProfilesDialog = viewModel::openProfilesDialog,
            onDismissProfilesDialog = viewModel::dismissProfilesDialog,
            onDeleteProfile = viewModel::deleteProfile,
            onClearAllProfiles = viewModel::clearAllProfiles,
            onUpdateMatchThreshold = viewModel::updateMatchThreshold,
            onClearToast = viewModel::clearToast,
            onRestartAll = viewModel::restartAllCameras,
            onRestartSlot = viewModel::restartCamera,
            onAttachSurface = viewModel::attachSurface,
            onDetachSurface = viewModel::detachSurface,
          )
        }
      }
    }
  }

  override fun onResume() {
    super.onResume()
    val granted = hasCameraPermission()
    viewModel.onPermissionResult(granted)
    viewModel.onResume()
  }

  override fun onPause() {
    viewModel.onPause()
    super.onPause()
  }

  private fun hasCameraPermission(): Boolean {
    return ContextCompat.checkSelfPermission(
      this,
      Manifest.permission.CAMERA,
    ) == PackageManager.PERMISSION_GRANTED
  }
}
