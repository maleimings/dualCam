package com.example.dualcamface.camera

import android.content.Context
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraManager
import android.os.Handler
import android.os.Looper
import android.util.Log

data class DiscoveredCamera(
  val cameraId: String,
  val displayName: String,
  val isExternalUsb: Boolean,
  val maxResolutionLabel: String,
)

/**
 * Discovers connected cameras (prioritizing external USB cameras) and listens for hot-plug events.
 */
class CameraDiscovery(
  context: Context,
  private val onCamerasChanged: (List<DiscoveredCamera>) -> Unit,
  private val onCameraAvailableId: (String) -> Unit = {},
) {
  companion object {
    private const val TAG = "CameraDiscovery"
  }

  val cameraManager: CameraManager =
    context.applicationContext.getSystemService(Context.CAMERA_SERVICE) as CameraManager

  private val mainHandler = Handler(Looper.getMainLooper())
  private var isRegistered = false

  private val availabilityCallback = object : CameraManager.AvailabilityCallback() {
    override fun onCameraAvailable(cameraId: String) {
      Log.d(TAG, "Camera available: $cameraId")
      refresh()
      onCameraAvailableId(cameraId)
    }

    override fun onCameraUnavailable(cameraId: String) {
      Log.d(TAG, "Camera unavailable: $cameraId")
    }
  }

  fun startListening() {
    if (!isRegistered) {
      cameraManager.registerAvailabilityCallback(availabilityCallback, mainHandler)
      isRegistered = true
    }
    refresh()
  }

  fun stopListening() {
    if (isRegistered) {
      cameraManager.unregisterAvailabilityCallback(availabilityCallback)
      isRegistered = false
    }
  }

  fun queryCameras(): List<DiscoveredCamera> {
    val ids = try {
      cameraManager.cameraIdList
    } catch (e: Exception) {
      Log.e(TAG, "Failed listing cameras", e)
      emptyArray()
    }

    return ids.mapNotNull { id ->
      try {
        val chars = cameraManager.getCameraCharacteristics(id)
        val facing = chars.get(CameraCharacteristics.LENS_FACING)
        val hwLevel = chars.get(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
        val isExternal = facing == CameraCharacteristics.LENS_FACING_EXTERNAL ||
          hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL
        val pixelArray = chars.get(CameraCharacteristics.SENSOR_INFO_PIXEL_ARRAY_SIZE)
        val maxRes = if (pixelArray != null) "${pixelArray.width}×${pixelArray.height}" else "Unknown"
        val facingText = when (facing) {
          CameraCharacteristics.LENS_FACING_EXTERNAL -> "USB Camera"
          CameraCharacteristics.LENS_FACING_FRONT -> "Front Camera"
          CameraCharacteristics.LENS_FACING_BACK -> "Rear Camera"
          else -> "Camera"
        }
        DiscoveredCamera(
          cameraId = id,
          displayName = "$facingText #$id",
          isExternalUsb = isExternal,
          maxResolutionLabel = maxRes,
        )
      } catch (e: Exception) {
        Log.w(TAG, "Skipping camera $id: ${e.message}")
        null
      }
    }.sortedWith(
      compareByDescending<DiscoveredCamera> { it.isExternalUsb }
        .thenBy { it.cameraId.toIntOrNull() ?: Int.MAX_VALUE }
        .thenBy { it.cameraId },
    )
  }

  fun refresh() {
    onCamerasChanged(queryCameras())
  }
}
