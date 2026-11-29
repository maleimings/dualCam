package com.example.dualcamface.camera

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.graphics.SurfaceTexture
import android.hardware.camera2.CameraAccessException
import android.hardware.camera2.CameraCaptureSession
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CameraDevice
import android.hardware.camera2.CameraManager
import android.hardware.camera2.CaptureRequest
import android.hardware.camera2.TotalCaptureResult
import android.hardware.camera2.params.OutputConfiguration
import android.hardware.camera2.params.SessionConfiguration
import android.media.ImageReader
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.SystemClock
import android.util.Log
import android.util.Range
import android.util.Size
import android.view.Surface
import java.util.concurrent.Executor
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs

enum class CameraStatus {
  IDLE,
  OPENING,
  STREAMING,
  DISCONNECTED,
  ERROR,
}

data class CameraFrame(
  val nv21Data: ByteArray,
  val width: Int,
  val height: Int,
  val rotationDegrees: Int,
  val timestampMs: Long,
)

/**
 * Manages an independent Camera2 streaming session for a single camera (such as an external USB
 * camera on RK3576), outputting simultaneously to a preview [SurfaceTexture] and an [ImageReader]
 * for real-time face detection.
 */
class CameraSession(
  val slotIndex: Int,
  val cameraId: String,
  private val cameraManager: CameraManager,
  private val onStatusChanged: (CameraStatus, String?, Size) -> Unit,
  private val onPreviewFpsUpdated: (Float) -> Unit,
  private val onFrameAvailable: (CameraFrame, onComplete: () -> Unit) -> Unit,
) {
  companion object {
    private const val TAG = "DualCamSession"
    private const val MAX_IMAGES = 2
  }

  private val lock = Any()
  private var handlerThread: HandlerThread? = null
  private var handler: Handler? = null

  private var cameraDevice: CameraDevice? = null
  private var captureSession: CameraCaptureSession? = null
  private var imageReader: ImageReader? = null
  private var previewSurface: Surface? = null
  private var attachedSurfaceTexture: SurfaceTexture? = null

  private var preferredSize: Size = Size(640, 480)
  private var activeSize: Size = Size(640, 480)
  private var sensorOrientation: Int = 0
  private var isStarted: Boolean = false

  private val isProcessingFrame = AtomicBoolean(false)
  private var nv21Buffer: ByteArray = ByteArray(0)

  // Preview FPS counter
  private var fpsFrameCount = 0
  private var fpsWindowStartMs = 0L

  fun setPreferredSize(size: Size) {
    val shouldRestart: Boolean
    synchronized(lock) {
      if (preferredSize == size) return
      preferredSize = size
      shouldRestart = isStarted && attachedSurfaceTexture != null
    }
    if (shouldRestart) {
      restartSession()
    }
  }

  fun attachSurface(surfaceTexture: SurfaceTexture) {
    val shouldOpen: Boolean
    synchronized(lock) {
      attachedSurfaceTexture = surfaceTexture
      shouldOpen = isStarted
    }
    if (shouldOpen) {
      openIfReady()
    }
  }

  fun detachSurface(surfaceTexture: SurfaceTexture) {
    synchronized(lock) {
      if (attachedSurfaceTexture !== surfaceTexture) return
      attachedSurfaceTexture = null
    }
    closeCameraResourcesOnly()
  }

  fun start() {
    synchronized(lock) {
      if (isStarted) return
      isStarted = true
      ensureBackgroundThread()
    }
    openIfReady()
  }

  fun stop() {
    synchronized(lock) {
      isStarted = false
    }
    closeCameraResourcesOnly()
    stopBackgroundThread()
    onStatusChanged(CameraStatus.IDLE, null, activeSize)
  }

  fun restartSession() {
    val canStart: Boolean
    synchronized(lock) {
      canStart = isStarted && attachedSurfaceTexture != null
    }
    closeCameraResourcesOnly()
    if (canStart) {
      openIfReady()
    }
  }

  private fun ensureBackgroundThread() {
    if (handlerThread == null) {
      val thread = HandlerThread("CameraSession-$cameraId").apply { start() }
      handlerThread = thread
      handler = Handler(thread.looper)
    }
  }

  private fun stopBackgroundThread() {
    val thread: HandlerThread?
    synchronized(lock) {
      thread = handlerThread
      handlerThread = null
      handler = null
    }
    thread?.quitSafely()
    try {
      thread?.join(500)
    } catch (_: InterruptedException) {
      Thread.currentThread().interrupt()
    }
  }

  @SuppressLint("MissingPermission")
  private fun openIfReady() {
    val camHandler: Handler
    val targetSize: Size
    synchronized(lock) {
      if (!isStarted || attachedSurfaceTexture == null || cameraDevice != null) return
      ensureBackgroundThread()
      camHandler = handler ?: return
      targetSize = preferredSize
    }

    camHandler.post {
      synchronized(lock) {
        if (!isStarted || attachedSurfaceTexture == null || cameraDevice != null) return@post
      }
      try {
        val characteristics = cameraManager.getCameraCharacteristics(cameraId)
        sensorOrientation = characteristics.get(CameraCharacteristics.SENSOR_ORIENTATION) ?: 0
        val chosen = chooseOptimalSize(characteristics, targetSize)
        activeSize = chosen
        onStatusChanged(CameraStatus.OPENING, "Opening camera $cameraId...", chosen)
        Log.i(TAG, "Opening cameraId=$cameraId at ${chosen.width}x${chosen.height} (sensorOrientation=$sensorOrientation)")

        cameraManager.openCamera(
          cameraId,
          object : CameraDevice.StateCallback() {
            override fun onOpened(camera: CameraDevice) {
              val shouldCreate: Boolean
              synchronized(lock) {
                if (!isStarted || attachedSurfaceTexture == null) {
                  camera.close()
                  return
                }
                cameraDevice = camera
                shouldCreate = true
              }
              if (shouldCreate) {
                createPreviewAndAnalysisSession(camera, characteristics, chosen)
              }
            }

            override fun onDisconnected(camera: CameraDevice) {
              Log.w(TAG, "Camera $cameraId disconnected")
              camera.close()
              synchronized(lock) {
                if (cameraDevice === camera) cameraDevice = null
              }
              onStatusChanged(CameraStatus.DISCONNECTED, "Camera $cameraId disconnected", activeSize)
            }

            override fun onError(camera: CameraDevice, error: Int) {
              Log.e(TAG, "Camera $cameraId error code=$error")
              camera.close()
              synchronized(lock) {
                if (cameraDevice === camera) cameraDevice = null
              }
              val msg = when (error) {
                ERROR_CAMERA_IN_USE -> "Camera in use"
                ERROR_MAX_CAMERAS_IN_USE -> "Max cameras in use (USB bandwidth or HAL limit)"
                ERROR_CAMERA_DISABLED -> "Camera disabled by policy"
                ERROR_CAMERA_DEVICE -> "Camera device error ($error)"
                ERROR_CAMERA_SERVICE -> "Camera service error ($error)"
                else -> "Camera error ($error)"
              }
              onStatusChanged(CameraStatus.ERROR, msg, activeSize)
            }
          },
          camHandler,
        )
      } catch (e: CameraAccessException) {
        Log.e(TAG, "CameraAccessException opening $cameraId", e)
        onStatusChanged(CameraStatus.ERROR, "Camera access error: ${e.message}", activeSize)
      } catch (e: SecurityException) {
        Log.e(TAG, "Missing CAMERA permission for $cameraId", e)
        onStatusChanged(CameraStatus.ERROR, "Camera permission required", activeSize)
      } catch (e: IllegalArgumentException) {
        Log.e(TAG, "Invalid cameraId $cameraId", e)
        onStatusChanged(CameraStatus.ERROR, "Camera $cameraId unavailable", activeSize)
      }
    }
  }

  private fun createPreviewAndAnalysisSession(
    camera: CameraDevice,
    characteristics: CameraCharacteristics,
    size: Size,
  ) {
    val camHandler: Handler
    val texture: SurfaceTexture
    synchronized(lock) {
      if (!isStarted || cameraDevice !== camera) return
      camHandler = handler ?: return
      texture = attachedSurfaceTexture ?: return
    }

    try {
      texture.setDefaultBufferSize(size.width, size.height)
      val prevSurface = Surface(texture)

      val reader = ImageReader.newInstance(size.width, size.height, ImageFormat.YUV_420_888, MAX_IMAGES)
      reader.setOnImageAvailableListener(
        { imageReader ->
          val image = try {
            imageReader.acquireLatestImage()
          } catch (_: IllegalStateException) {
            null
          } ?: return@setOnImageAvailableListener

          if (!isProcessingFrame.compareAndSet(false, true)) {
            image.close()
            return@setOnImageAvailableListener
          }

          val frame: CameraFrame? = try {
            val width = image.width
            val height = image.height
            val required = YuvConverter.requiredNv21Size(width, height)
            if (nv21Buffer.size != required) {
              nv21Buffer = ByteArray(required)
            }
            val copied = YuvConverter.yuv420888ToNv21(image, nv21Buffer)
            CameraFrame(
              nv21Data = copied,
              width = width,
              height = height,
              rotationDegrees = computeRotationDegrees(),
              timestampMs = SystemClock.elapsedRealtime(),
            )
          } catch (e: Exception) {
            Log.w(TAG, "Frame conversion failed on camera $cameraId: ${e.message}")
            null
          } finally {
            // Always release Camera2 HAL buffer immediately so preview never stalls.
            image.close()
          }

          if (frame == null) {
            isProcessingFrame.set(false)
            return@setOnImageAvailableListener
          }

          onFrameAvailable(frame) {
            isProcessingFrame.set(false)
          }
        },
        camHandler,
      )

      synchronized(lock) {
        previewSurface?.release()
        imageReader?.close()
        previewSurface = prevSurface
        imageReader = reader
      }

      val stateCallback = object : CameraCaptureSession.StateCallback() {
        override fun onConfigured(session: CameraCaptureSession) {
          synchronized(lock) {
            if (!isStarted || cameraDevice !== camera) {
              session.close()
              return
            }
            captureSession = session
          }
          startRepeatingPreview(camera, session, characteristics, prevSurface, reader.surface, camHandler)
        }

        override fun onConfigureFailed(session: CameraCaptureSession) {
          Log.e(TAG, "CaptureSession configure failed for camera $cameraId at ${size.width}x${size.height}")
          onStatusChanged(
            CameraStatus.ERROR,
            "Stream config failed (${size.width}x${size.height}). Try 640x480.",
            size,
          )
        }
      }

      if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
        val configs = listOf(
          OutputConfiguration(prevSurface),
          OutputConfiguration(reader.surface),
        )
        val executor = Executor { command -> camHandler.post(command) }
        val sessionConfig = SessionConfiguration(
          SessionConfiguration.SESSION_REGULAR,
          configs,
          executor,
          stateCallback,
        )
        camera.createCaptureSession(sessionConfig)
      } else {
        @Suppress("DEPRECATION")
        camera.createCaptureSession(listOf(prevSurface, reader.surface), stateCallback, camHandler)
      }
    } catch (e: Exception) {
      Log.e(TAG, "Failed creating capture session for $cameraId", e)
      onStatusChanged(CameraStatus.ERROR, "Session error: ${e.message}", size)
    }
  }

  private fun startRepeatingPreview(
    camera: CameraDevice,
    session: CameraCaptureSession,
    characteristics: CameraCharacteristics,
    prevSurface: Surface,
    analysisSurface: Surface,
    camHandler: Handler,
  ) {
    try {
      val builder = camera.createCaptureRequest(CameraDevice.TEMPLATE_PREVIEW).apply {
        addTarget(prevSurface)
        addTarget(analysisSurface)

        val aeModes = characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES)
        if (aeModes?.contains(CaptureRequest.CONTROL_AE_MODE_ON) == true) {
          set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_ON)
        }

        val awbModes = characteristics.get(CameraCharacteristics.CONTROL_AWB_AVAILABLE_MODES)
        if (awbModes?.contains(CaptureRequest.CONTROL_AWB_MODE_AUTO) == true) {
          set(CaptureRequest.CONTROL_AWB_MODE, CaptureRequest.CONTROL_AWB_MODE_AUTO)
        }

        val afModes = characteristics.get(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
        if (afModes != null) {
          when {
            afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO) ->
              set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_VIDEO)
            afModes.contains(CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE) ->
              set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_CONTINUOUS_PICTURE)
            afModes.contains(CaptureRequest.CONTROL_AF_MODE_AUTO) ->
              set(CaptureRequest.CONTROL_AF_MODE, CaptureRequest.CONTROL_AF_MODE_AUTO)
          }
        }

        val fpsRanges = characteristics.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES)
        val bestRange = selectBestFpsRange(fpsRanges)
        if (bestRange != null) {
          set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, bestRange)
        }
      }

      fpsFrameCount = 0
      fpsWindowStartMs = SystemClock.elapsedRealtime()

      session.setRepeatingRequest(
        builder.build(),
        object : CameraCaptureSession.CaptureCallback() {
          override fun onCaptureCompleted(
            session: CameraCaptureSession,
            request: CaptureRequest,
            result: TotalCaptureResult,
          ) {
            fpsFrameCount++
            val now = SystemClock.elapsedRealtime()
            val elapsed = now - fpsWindowStartMs
            if (elapsed >= 1000L) {
              val fps = fpsFrameCount * 1000f / elapsed
              fpsFrameCount = 0
              fpsWindowStartMs = now
              onPreviewFpsUpdated(fps)
            }
          }
        },
        camHandler,
      )

      Log.i(TAG, "Camera $cameraId streaming at ${activeSize.width}x${activeSize.height}")
      onStatusChanged(CameraStatus.STREAMING, null, activeSize)
    } catch (e: Exception) {
      Log.e(TAG, "Failed starting repeating request on $cameraId", e)
      onStatusChanged(CameraStatus.ERROR, "Capture error: ${e.message}", activeSize)
    }
  }

  private fun closeCameraResourcesOnly() {
    val session: CameraCaptureSession?
    val device: CameraDevice?
    val reader: ImageReader?
    val surface: Surface?
    synchronized(lock) {
      session = captureSession
      device = cameraDevice
      reader = imageReader
      surface = previewSurface
      captureSession = null
      cameraDevice = null
      imageReader = null
      previewSurface = null
    }
    try {
      session?.stopRepeating()
    } catch (_: Exception) {
    }
    try {
      session?.close()
    } catch (_: Exception) {
    }
    try {
      device?.close()
    } catch (_: Exception) {
    }
    try {
      reader?.close()
    } catch (_: Exception) {
    }
    try {
      surface?.release()
    } catch (_: Exception) {
    }
    isProcessingFrame.set(false)
  }

  private fun computeRotationDegrees(): Int {
    // External USB cameras on RK3576 report sensorOrientation = 0 and output upright landscape frames.
    return ((sensorOrientation % 360) + 360) % 360
  }

  private fun selectBestFpsRange(ranges: Array<Range<Int>>?): Range<Int>? {
    if (ranges.isNullOrEmpty()) return null
    return ranges.maxWithOrNull(compareBy<Range<Int>> { it.upper }.thenBy { it.lower })
  }

  private fun chooseOptimalSize(characteristics: CameraCharacteristics, preferred: Size): Size {
    val map = characteristics.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
      ?: return preferred

    val previewSizes = map.getOutputSizes(SurfaceTexture::class.java)?.toSet() ?: emptySet()
    val yuvSizes = map.getOutputSizes(ImageFormat.YUV_420_888)?.toSet() ?: emptySet()
    val commonSizes = previewSizes.intersect(yuvSizes)
    val candidates = if (commonSizes.isNotEmpty()) commonSizes else previewSizes

    if (candidates.isEmpty()) return preferred
    if (candidates.contains(preferred)) return preferred

    val targetArea = preferred.width * preferred.height
    return candidates.minByOrNull { size ->
      abs(size.width * size.height - targetArea)
    } ?: preferred
  }
}
