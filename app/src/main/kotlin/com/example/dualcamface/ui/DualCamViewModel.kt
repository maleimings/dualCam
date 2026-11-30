package com.example.dualcamface.ui

import android.app.Application
import android.graphics.SurfaceTexture
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.util.Log
import android.util.Size
import androidx.lifecycle.AndroidViewModel
import com.example.dualcamface.camera.CameraDiscovery
import com.example.dualcamface.camera.CameraFrame
import com.example.dualcamface.camera.CameraSession
import com.example.dualcamface.camera.CameraStatus
import com.example.dualcamface.camera.DiscoveredCamera
import com.example.dualcamface.detection.CameraRole
import com.example.dualcamface.detection.DetectedFace
import com.example.dualcamface.detection.LivenessStatus
import com.example.dualcamface.recognition.EnrolledFaceProfile
import com.example.dualcamface.recognition.FaceDatabase
import com.example.dualcamface.recognition.FaceMath
import com.example.dualcamface.recognition.IrLivenessVerifier
import com.example.dualcamface.recognition.IrSnapshot
import com.example.dualcamface.recognition.NormalizedFaceBox
import com.example.dualcamface.rknn.RknnFacePipeline
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.update
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference

enum class ResolutionPreset(val label: String, val size: Size) {
  VGA("640×480", Size(640, 480)),
  HD("1280×720", Size(1280, 720)),
}

data class EnrollmentDraft(
  val embedding: FloatArray,
  val alignedRgb112: ByteArray?,
  val thumbnailPngBytes: ByteArray?,
  val capturedAtMs: Long,
  val livenessVerified: Boolean,
)

data class CameraSlotUiState(
  val slotIndex: Int,
  val role: CameraRole,
  val cameraId: String? = null,
  val displayName: String = "USB Camera ${slotIndex + 1}",
  val status: CameraStatus = CameraStatus.IDLE,
  val statusMessage: String? = "Waiting for USB camera...",
  val frameWidth: Int = 640,
  val frameHeight: Int = 480,
  val previewFps: Float = 0f,
  val detectionTimeMs: Long = 0L,
  val recognitionTimeMs: Long = 0L,
  val chromaSaturation: Float = 0f,
  val faces: List<DetectedFace> = emptyList(),
)

data class DualCamUiState(
  val hasCameraPermission: Boolean = false,
  val rknnReady: Boolean = false,
  val rknnStatus: String = "Loading RK3576 RKNN NPU models...",
  val slots: List<CameraSlotUiState> = listOf(
    CameraSlotUiState(slotIndex = 0, role = CameraRole.IR, displayName = "IR Camera 1"),
    CameraSlotUiState(slotIndex = 1, role = CameraRole.RGB, displayName = "RGB Camera 2"),
  ),
  val discoveredCount: Int = 0,
  val resolutionPreset: ResolutionPreset = ResolutionPreset.VGA,
  val irEcoMode: Boolean = true,
  val irSleeping: Boolean = false,
  val requireIrLiveness: Boolean = true,
  val matchThreshold: Float = 0.42f,
  val showLandmarks: Boolean = true,
  val showMetrics: Boolean = true,
  val mirrorPreview: Boolean = false,
  val enrolledProfiles: List<EnrolledFaceProfile> = emptyList(),
  val canEnrollNow: Boolean = false,
  val enrollDialogDraft: EnrollmentDraft? = null,
  val showProfilesDialog: Boolean = false,
  val toastMessage: String? = null,
) {
  val totalFacesDetected: Int
    get() = slots.sumOf { it.faces.size }

  val activeStreamingCount: Int
    get() = slots.count { it.status == CameraStatus.STREAMING }
}

class DualCamViewModel(application: Application) : AndroidViewModel(application) {
  companion object {
    private const val TAG = "DualCamViewModel"
    private const val MAX_SLOTS = 2
    private const val DRAFT_STALENESS_MS = 2500L
    private const val IR_ECO_IDLE_SLEEP_MS = 5000L
    private val IR_ECO_SIZE = Size(320, 240)
  }

  private val rknnPipeline = RknnFacePipeline(application)
  private val faceDatabase = FaceDatabase(application)
  private val initExecutor = Executors.newSingleThreadExecutor()
  private val mainHandler = Handler(Looper.getMainLooper())

  private val _uiState = MutableStateFlow(
    DualCamUiState(enrolledProfiles = faceDatabase.listProfiles()),
  )
  val uiState: StateFlow<DualCamUiState> = _uiState.asStateFlow()

  private val sessions = arrayOfNulls<CameraSession>(MAX_SLOTS)
  private val surfaces = arrayOfNulls<SurfaceTexture>(MAX_SLOTS)
  private val boundCameraIds = arrayOfNulls<String>(MAX_SLOTS)

  private val latestIrSnapshot = AtomicReference<IrSnapshot?>(null)
  private val latestEnrollmentDraft = AtomicReference<EnrollmentDraft?>(null)

  @Volatile
  private var autoRoleCalibrated = false
  private val slotChromaSamples = FloatArray(MAX_SLOTS) { -1f }
  private var isResumed = false
  @Volatile
  private var lastRgbFaceSeenMs = 0L

  private val irSleepRunnable = Runnable {
    maybePutIrCameraToSleep()
  }

  private val discovery = CameraDiscovery(
    context = application,
    onCamerasChanged = { discovered -> handleDiscoveredCameras(discovered) },
    onCameraAvailableId = { availableId ->
      for (i in 0 until MAX_SLOTS) {
        if (boundCameraIds[i] == availableId) {
          sessions[i]?.onCameraBecameAvailable()
        }
      }
    },
  )

  init {
    initExecutor.execute {
      val ok = rknnPipeline.init()
      _uiState.update {
        it.copy(
          rknnReady = ok,
          rknnStatus = if (ok) rknnPipeline.runtimeInfo else (rknnPipeline.initError ?: "RKNN init failed"),
        )
      }
    }
  }

  fun onPermissionResult(granted: Boolean) {
    _uiState.update { it.copy(hasCameraPermission = granted) }
    if (granted) {
      discovery.startListening()
      if (isResumed) startAllSessions()
    }
  }

  fun onResume() {
    isResumed = true
    if (_uiState.value.hasCameraPermission) {
      discovery.startListening()
      startAllSessions()
    }
  }

  fun onPause() {
    isResumed = false
    stopAllSessions()
    discovery.stopListening()
  }

  fun attachSurface(slotIndex: Int, surfaceTexture: SurfaceTexture) {
    if (slotIndex !in 0 until MAX_SLOTS) return
    surfaces[slotIndex] = surfaceTexture
    sessions[slotIndex]?.attachSurface(surfaceTexture)
  }

  fun detachSurface(slotIndex: Int, surfaceTexture: SurfaceTexture) {
    if (slotIndex !in 0 until MAX_SLOTS) return
    if (surfaces[slotIndex] === surfaceTexture) {
      surfaces[slotIndex] = null
    }
    sessions[slotIndex]?.detachSurface(surfaceTexture)
  }

  fun selectResolution(preset: ResolutionPreset) {
    if (_uiState.value.resolutionPreset == preset) return
    _uiState.update { it.copy(resolutionPreset = preset) }
    applySessionThermalConfig()
  }

  fun toggleIrEcoMode() {
    val nextEco = !_uiState.value.irEcoMode
    _uiState.update {
      it.copy(
        irEcoMode = nextEco,
        toastMessage = if (nextEco) {
          "IR Eco ON: IR sleeps when idle & uses 320×240 to stay cool"
        } else {
          "IR Always On: continuous dual-camera streaming"
        },
      )
    }
    applySessionThermalConfig()
    if (!nextEco) {
      mainHandler.removeCallbacks(irSleepRunnable)
      wakeIrCameraIfNeeded()
    } else {
      scheduleIrSleepCheck(IR_ECO_IDLE_SLEEP_MS)
    }
  }

  fun toggleRequireIrLiveness() {
    _uiState.update { it.copy(requireIrLiveness = !it.requireIrLiveness) }
  }

  fun swapCameraRoles() {
    autoRoleCalibrated = true
    latestIrSnapshot.set(null)
    latestEnrollmentDraft.set(null)
    mainHandler.removeCallbacks(irSleepRunnable)
    _uiState.update { state ->
      val swapped = state.slots.map { slot ->
        val nextRole = if (slot.role == CameraRole.IR) CameraRole.RGB else CameraRole.IR
        slot.copy(role = nextRole, faces = emptyList())
      }
      state.copy(
        slots = swapped,
        irSleeping = false,
        canEnrollNow = false,
        toastMessage = "Swapped IR / RGB camera roles",
      )
    }
    applySessionThermalConfig()
    if (isResumed && _uiState.value.hasCameraPermission) {
      startAllSessions()
    }
  }

  fun updateMatchThreshold(value: Float) {
    _uiState.update { it.copy(matchThreshold = value.coerceIn(0.25f, 0.75f)) }
  }

  fun toggleLandmarks() {
    _uiState.update { it.copy(showLandmarks = !it.showLandmarks) }
  }

  fun toggleMetrics() {
    _uiState.update { it.copy(showMetrics = !it.showMetrics) }
  }

  fun toggleMirror() {
    _uiState.update { it.copy(mirrorPreview = !it.mirrorPreview) }
  }

  fun openEnrollDialog() {
    val draft = latestEnrollmentDraft.get()
    val now = SystemClock.elapsedRealtime()
    if (draft == null || (now - draft.capturedAtMs) > DRAFT_STALENESS_MS) {
      _uiState.update {
        it.copy(
          toastMessage = if (it.requireIrLiveness) {
            "Look directly at both RGB & IR cameras to capture a live face"
          } else {
            "No face detected in the RGB camera yet"
          },
        )
      }
      return
    }
    _uiState.update { it.copy(enrollDialogDraft = draft) }
  }

  fun dismissEnrollDialog() {
    _uiState.update { it.copy(enrollDialogDraft = null) }
  }

  fun confirmEnroll(name: String) {
    val draft = _uiState.value.enrollDialogDraft ?: return
    val saved = faceDatabase.enroll(
      name = name,
      rawEmbedding = draft.embedding,
      alignedRgb112 = draft.alignedRgb112,
    )
    _uiState.update {
      it.copy(
        enrollDialogDraft = null,
        enrolledProfiles = faceDatabase.listProfiles(),
        toastMessage = "Enrolled '${saved.name}' (${saved.sampleCount} sample${if (saved.sampleCount == 1) "" else "s"}) on RKNN NPU",
      )
    }
  }

  fun openProfilesDialog() {
    _uiState.update {
      it.copy(
        showProfilesDialog = true,
        enrolledProfiles = faceDatabase.listProfiles(),
      )
    }
  }

  fun dismissProfilesDialog() {
    _uiState.update { it.copy(showProfilesDialog = false) }
  }

  fun deleteProfile(profileId: String) {
    faceDatabase.delete(profileId)
    _uiState.update {
      it.copy(
        enrolledProfiles = faceDatabase.listProfiles(),
        toastMessage = "Removed face profile",
      )
    }
  }

  fun clearAllProfiles() {
    faceDatabase.clearAll()
    _uiState.update {
      it.copy(
        enrolledProfiles = emptyList(),
        toastMessage = "Cleared all enrolled faces",
      )
    }
  }

  fun clearToast() {
    _uiState.update { it.copy(toastMessage = null) }
  }

  fun restartCamera(slotIndex: Int) {
    if (slotIndex !in 0 until MAX_SLOTS) return
    sessions[slotIndex]?.restartSession() ?: discovery.refresh()
  }

  fun restartAllCameras() {
    discovery.refresh()
    sessions.forEach { it?.restartSession() }
  }

  private fun handleDiscoveredCameras(discovered: List<DiscoveredCamera>) {
    Log.i(TAG, "Discovered ${discovered.size} cameras: ${discovered.map { it.cameraId }}")
    val topTwo = discovered.take(MAX_SLOTS)
    _uiState.update { it.copy(discoveredCount = discovered.size) }

    for (slotIndex in 0 until MAX_SLOTS) {
      val cam = topTwo.getOrNull(slotIndex)
      val currentId = boundCameraIds[slotIndex]
      if (cam == null) {
        if (currentId != null) teardownSlot(slotIndex)
        updateSlotState(slotIndex) {
          it.copy(
            cameraId = null,
            displayName = "USB Camera ${slotIndex + 1}",
            status = CameraStatus.DISCONNECTED,
            statusMessage = "No camera connected in slot ${slotIndex + 1}",
            previewFps = 0f,
            detectionTimeMs = 0L,
            recognitionTimeMs = 0L,
            faces = emptyList(),
          )
        }
      } else if (cam.cameraId != currentId) {
        autoRoleCalibrated = false
        slotChromaSamples[slotIndex] = -1f
        bindSlotToCamera(slotIndex, cam)
      } else if (sessions[slotIndex]?.isInErrorOrDisconnected() == true) {
        sessions[slotIndex]?.onCameraBecameAvailable()
      }
    }
  }

  private fun bindSlotToCamera(slotIndex: Int, cam: DiscoveredCamera) {
    teardownSlot(slotIndex)
    boundCameraIds[slotIndex] = cam.cameraId

    val session = CameraSession(
      slotIndex = slotIndex,
      cameraId = cam.cameraId,
      cameraManager = discovery.cameraManager,
      onStatusChanged = { status, msg, size ->
        updateSlotState(slotIndex) { prev ->
          prev.copy(
            status = status,
            statusMessage = msg,
            frameWidth = size.width,
            frameHeight = size.height,
            faces = if (status == CameraStatus.STREAMING) prev.faces else emptyList(),
          )
        }
      },
      onPreviewFpsUpdated = { fps ->
        updateSlotState(slotIndex) { it.copy(previewFps = fps) }
      },
      onFrameAvailable = { frame, onComplete ->
        rknnPipeline.slotExecutors[slotIndex].execute {
          try {
            processFrameOnNpu(slotIndex, frame)
          } catch (e: Exception) {
            Log.w(TAG, "NPU frame processing failed on slot $slotIndex: ${e.message}")
          } finally {
            onComplete()
          }
        }
      },
    )

    session.setPreferredSize(preferredSizeForSlot(slotIndex))
    session.setPreferLowFps(_uiState.value.irEcoMode)
    sessions[slotIndex] = session

    updateSlotState(slotIndex) {
      it.copy(
        cameraId = cam.cameraId,
        displayName = cam.displayName,
        status = CameraStatus.IDLE,
        statusMessage = "Initializing ${cam.displayName}...",
        faces = emptyList(),
      )
    }

    surfaces[slotIndex]?.let { session.attachSurface(it) }
    if (isResumed && _uiState.value.hasCameraPermission) {
      session.start()
    }
  }

  private fun processFrameOnNpu(slotIndex: Int, frame: CameraFrame) {
    if (!rknnPipeline.isReady()) return

    val saturation = rknnPipeline.measureChromaSaturation(frame)
    maybeAutoAssignIrRgbRoles(slotIndex, saturation)

    val state = _uiState.value
    val role = state.slots.getOrNull(slotIndex)?.role ?: return
    val nowMs = SystemClock.elapsedRealtime()

    if (role == CameraRole.IR) {
      val detOut = rknnPipeline.detect(
        slotIndex = slotIndex,
        frame = frame,
        scoreThreshold = 0.45f,
        nmsThreshold = 0.40f,
      )

      val invW = 1f / frame.width.toFloat()
      val invH = 1f / frame.height.toFloat()
      val normIrBoxes = ArrayList<NormalizedFaceBox>(detOut.detections.size)
      val detectedFaces = detOut.detections.map { d ->
        val irStats = rknnPipeline.computeIrRoiStats(frame, d.box)
        normIrBoxes.add(
          NormalizedFaceBox(
            left = d.box.left * invW,
            top = d.box.top * invH,
            right = d.box.right * invW,
            bottom = d.box.bottom * invH,
            score = d.score,
            irStats = irStats,
          ),
        )
        DetectedFace(
          boundingBox = d.box,
          score = d.score,
          landmarks5 = d.landmarks5,
          landmarkPoints = d.landmarkPoints,
          livenessStatus = LivenessStatus.IR_ONLY,
          livenessScore = d.score,
          livenessReason = "IR Luma ${irStats.meanLuma.toInt()} · σ=${irStats.stdLuma.toInt()}",
          irStats = irStats,
        )
      }

      latestIrSnapshot.set(IrSnapshot(timestampMs = nowMs, faces = normIrBoxes))

      updateSlotState(slotIndex) { prev ->
        prev.copy(
          faces = detectedFaces,
          frameWidth = frame.width,
          frameHeight = frame.height,
          detectionTimeMs = detOut.inferenceTimeMs,
          recognitionTimeMs = 0L,
          chromaSaturation = saturation,
        )
      }
    } else {
      // RGB camera: SCRFD detection -> Dual-camera IR liveness verification -> ArcFace RKNN recognition
      val detOut = rknnPipeline.detect(
        slotIndex = slotIndex,
        frame = frame,
        scoreThreshold = 0.50f,
        nmsThreshold = 0.40f,
      )

      // On-demand IR wakeup in Thermal Eco Mode: wake IR only when a face is present in RGB!
      if (state.irEcoMode && autoRoleCalibrated) {
        if (detOut.detections.isNotEmpty()) {
          lastRgbFaceSeenMs = nowMs
          if (state.irSleeping) {
            mainHandler.post { wakeIrCameraIfNeeded() }
          }
          scheduleIrSleepCheck(IR_ECO_IDLE_SLEEP_MS)
        } else if (!state.irSleeping && (nowMs - lastRgbFaceSeenMs) > IR_ECO_IDLE_SLEEP_MS) {
          scheduleIrSleepCheck(100L)
        }
      }

      val irSnapshot = latestIrSnapshot.get()
      val invW = 1f / frame.width.toFloat()
      val invH = 1f / frame.height.toFloat()
      val requireIr = state.requireIrLiveness
      val threshold = state.matchThreshold

      var totalRecMs = 0L
      var bestDraft: EnrollmentDraft? = null
      var largestLiveArea = -1f

      val detectedFaces = detOut.detections.map { d ->
        val normRgb = NormalizedFaceBox(
          left = d.box.left * invW,
          top = d.box.top * invH,
          right = d.box.right * invW,
          bottom = d.box.bottom * invH,
          score = d.score,
        )
        val liveness = if (state.irEcoMode && state.irSleeping) {
          com.example.dualcamface.recognition.LivenessDecision(
            status = LivenessStatus.CHECKING,
            score = 0f,
            reason = "Waking IR camera...",
          )
        } else {
          IrLivenessVerifier.verify(normRgb, irSnapshot, nowMs)
        }
        val allowRecognition = !requireIr || liveness.status == LivenessStatus.LIVE

        var matchedName: String? = null
        var matchedSim = 0f

        if (allowRecognition) {
          val area = d.box.width() * d.box.height()
          val shouldCaptureCrop = area > largestLiveArea
          val embOut = rknnPipeline.extractEmbedding(
            frame = frame,
            landmarks5 = d.landmarks5,
            captureAlignedCrop = shouldCaptureCrop,
          )
          if (embOut != null) {
            totalRecMs += embOut.inferenceTimeMs
            val match = faceDatabase.match(embOut.embedding, threshold)
            matchedName = match.name
            matchedSim = match.similarity

            if (shouldCaptureCrop) {
              largestLiveArea = area
              bestDraft = EnrollmentDraft(
                embedding = embOut.embedding,
                alignedRgb112 = embOut.alignedRgb112,
                thumbnailPngBytes = FaceMath.rgb112ToPngBytes(embOut.alignedRgb112),
                capturedAtMs = nowMs,
                livenessVerified = liveness.status == LivenessStatus.LIVE,
              )
            }
          }
        }

        DetectedFace(
          boundingBox = d.box,
          score = d.score,
          landmarks5 = d.landmarks5,
          landmarkPoints = d.landmarkPoints,
          livenessStatus = liveness.status,
          livenessScore = liveness.score,
          livenessReason = liveness.reason,
          recognizedName = matchedName,
          similarity = matchedSim,
        )
      }

      if (bestDraft != null) {
        latestEnrollmentDraft.set(bestDraft)
      }
      val freshDraft = latestEnrollmentDraft.get()?.let { (nowMs - it.capturedAtMs) <= DRAFT_STALENESS_MS } == true

      _uiState.update { prev ->
        val updatedSlots = prev.slots.toMutableList()
        if (slotIndex in updatedSlots.indices) {
          updatedSlots[slotIndex] = updatedSlots[slotIndex].copy(
            faces = detectedFaces,
            frameWidth = frame.width,
            frameHeight = frame.height,
            detectionTimeMs = detOut.inferenceTimeMs,
            recognitionTimeMs = totalRecMs,
            chromaSaturation = saturation,
          )
        }
        prev.copy(slots = updatedSlots, canEnrollNow = freshDraft)
      }
    }
  }

  private fun maybeAutoAssignIrRgbRoles(slotIndex: Int, saturation: Float) {
    if (autoRoleCalibrated) return
    slotChromaSamples[slotIndex] = saturation
    val s0 = slotChromaSamples[0]
    val s1 = slotChromaSamples[1]

    // If only one slot has reported frames so far and it clearly has strong color (RGB) or pure monochrome (IR),
    // assign its role right away instead of waiting indefinitely if the second camera is slow or offline.
    val otherIdx = if (slotIndex == 0) 1 else 0
    if (slotChromaSamples[otherIdx] < 0f && saturation >= 0f) {
      val detectedRole = when {
        saturation > 5.0f -> CameraRole.RGB
        saturation < 1.2f -> CameraRole.IR
        else -> null
      }
      if (detectedRole != null && _uiState.value.slots[slotIndex].role != detectedRole) {
        Log.i(TAG, "Early auto-role: Slot $slotIndex -> $detectedRole (sat=$saturation)")
        _uiState.update { state ->
          state.copy(
            slots = state.slots.mapIndexed { idx, slot ->
              slot.copy(
                role = if (idx == slotIndex) detectedRole else if (detectedRole == CameraRole.RGB) CameraRole.IR else CameraRole.RGB,
              )
            },
          )
        }
        mainHandler.post { applySessionThermalConfig() }
      }
      if (_uiState.value.discoveredCount <= 1) return
    }

    if (s0 < 0f || s1 < 0f) return

    // Compare relative chroma saturation across both cameras: RGB always has higher color variance than monochrome IR
    if (s0 > s1 * 1.4f && (s0 - s1) > 1.0f) {
      autoRoleCalibrated = true
      Log.i(TAG, "Auto-detected Slot 0 as RGB (sat=$s0) and Slot 1 as IR (sat=$s1)")
      _uiState.update { state ->
        state.copy(
          slots = state.slots.mapIndexed { idx, slot ->
            slot.copy(role = if (idx == 0) CameraRole.RGB else CameraRole.IR)
          },
        )
      }
      mainHandler.post {
        applySessionThermalConfig()
        if (_uiState.value.irEcoMode) scheduleIrSleepCheck(IR_ECO_IDLE_SLEEP_MS)
      }
    } else if (s1 > s0 * 1.4f && (s1 - s0) > 1.0f) {
      autoRoleCalibrated = true
      Log.i(TAG, "Auto-detected Slot 0 as IR (sat=$s0) and Slot 1 as RGB (sat=$s1)")
      _uiState.update { state ->
        state.copy(
          slots = state.slots.mapIndexed { idx, slot ->
            slot.copy(role = if (idx == 0) CameraRole.IR else CameraRole.RGB)
          },
        )
      }
      mainHandler.post {
        applySessionThermalConfig()
        if (_uiState.value.irEcoMode) scheduleIrSleepCheck(IR_ECO_IDLE_SLEEP_MS)
      }
    }
  }

  private fun preferredSizeForSlot(slotIndex: Int): Size {
    val state = _uiState.value
    val role = state.slots.getOrNull(slotIndex)?.role
    return if (state.irEcoMode && role == CameraRole.IR) {
      IR_ECO_SIZE
    } else {
      state.resolutionPreset.size
    }
  }

  private fun applySessionThermalConfig() {
    val eco = _uiState.value.irEcoMode
    for (i in 0 until MAX_SLOTS) {
      val s = sessions[i] ?: continue
      s.setPreferLowFps(eco)
      s.setPreferredSize(preferredSizeForSlot(i))
    }
  }

  private fun irSlotIndex(): Int {
    return _uiState.value.slots.indexOfFirst { it.role == CameraRole.IR }
  }

  private fun scheduleIrSleepCheck(delayMs: Long) {
    mainHandler.removeCallbacks(irSleepRunnable)
    mainHandler.postDelayed(irSleepRunnable, delayMs)
  }

  private fun maybePutIrCameraToSleep() {
    val state = _uiState.value
    if (!state.irEcoMode || !autoRoleCalibrated || !isResumed) return
    val now = SystemClock.elapsedRealtime()
    if ((now - lastRgbFaceSeenMs) < IR_ECO_IDLE_SLEEP_MS) {
      scheduleIrSleepCheck(IR_ECO_IDLE_SLEEP_MS - (now - lastRgbFaceSeenMs))
      return
    }
    val irIdx = irSlotIndex()
    if (irIdx !in 0 until MAX_SLOTS) return
    val irSession = sessions[irIdx] ?: return
    if (state.irSleeping) return

    Log.i(TAG, "IR Eco Mode: putting IR camera (slot $irIdx) to sleep to keep hardware cool")
    irSession.stop()
    latestIrSnapshot.set(null)
    _uiState.update { prev ->
      val updated = prev.slots.toMutableList()
      if (irIdx in updated.indices) {
        updated[irIdx] = updated[irIdx].copy(
          status = CameraStatus.IDLE,
          statusMessage = "IR Standby (Eco — auto-wakes on face)",
          previewFps = 0f,
          detectionTimeMs = 0L,
          faces = emptyList(),
        )
      }
      prev.copy(slots = updated, irSleeping = true)
    }
  }

  private fun wakeIrCameraIfNeeded() {
    if (!isResumed || !_uiState.value.hasCameraPermission) return
    val irIdx = irSlotIndex()
    if (irIdx !in 0 until MAX_SLOTS) return
    val irSession = sessions[irIdx] ?: return
    if (!_uiState.value.irSleeping && irSession.isStreamingOrOpening()) return

    Log.i(TAG, "IR Eco Mode: waking IR camera (slot $irIdx) for face liveness verification")
    _uiState.update { it.copy(irSleeping = false) }
    irSession.setPreferredSize(preferredSizeForSlot(irIdx))
    irSession.setPreferLowFps(_uiState.value.irEcoMode)
    surfaces[irIdx]?.let { irSession.attachSurface(it) }
    irSession.start()
  }

  private fun teardownSlot(slotIndex: Int) {
    sessions[slotIndex]?.stop()
    sessions[slotIndex] = null
    boundCameraIds[slotIndex] = null
  }

  private fun startAllSessions() {
    for (slotIndex in 0 until MAX_SLOTS) {
      val session = sessions[slotIndex] ?: continue
      surfaces[slotIndex]?.let { session.attachSurface(it) }
      session.start()
    }
  }

  private fun stopAllSessions() {
    mainHandler.removeCallbacks(irSleepRunnable)
    _uiState.update { it.copy(irSleeping = false) }
    for (slotIndex in 0 until MAX_SLOTS) {
      sessions[slotIndex]?.stop()
    }
  }

  private fun updateSlotState(
    slotIndex: Int,
    transform: (CameraSlotUiState) -> CameraSlotUiState,
  ) {
    _uiState.update { state ->
      val updatedSlots = state.slots.toMutableList()
      if (slotIndex in updatedSlots.indices) {
        updatedSlots[slotIndex] = transform(updatedSlots[slotIndex])
      }
      state.copy(slots = updatedSlots)
    }
  }

  override fun onCleared() {
    mainHandler.removeCallbacks(irSleepRunnable)
    discovery.stopListening()
    for (i in 0 until MAX_SLOTS) {
      teardownSlot(i)
      surfaces[i] = null
    }
    rknnPipeline.release()
    initExecutor.shutdownNow()
    super.onCleared()
  }
}
