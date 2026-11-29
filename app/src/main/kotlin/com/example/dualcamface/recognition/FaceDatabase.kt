package com.example.dualcamface.recognition

import android.content.Context
import android.graphics.Bitmap
import android.util.Base64
import android.util.Log
import org.json.JSONArray
import org.json.JSONObject
import java.io.ByteArrayOutputStream
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import kotlin.math.sqrt

data class EnrolledFaceProfile(
  val id: String,
  val name: String,
  val embeddings: List<FloatArray>,
  val thumbnailPngBytes: ByteArray?,
  val updatedAtMs: Long,
) {
  val sampleCount: Int get() = embeddings.size
}

data class FaceMatchResult(
  val profileId: String?,
  val name: String?,
  val similarity: Float,
  val isMatch: Boolean,
)

/**
 * Pure math helpers + persistent on-device ArcFace embedding database.
 */
object FaceMath {
  fun l2Normalize(vec: FloatArray): FloatArray {
    var sumSq = 0.0
    for (v in vec) sumSq += v.toDouble() * v.toDouble()
    val norm = sqrt(sumSq)
    if (norm < 1e-12) return vec.copyOf()
    val inv = (1.0 / norm).toFloat()
    return FloatArray(vec.size) { i -> vec[i] * inv }
  }

  fun cosineSimilarity(a: FloatArray, b: FloatArray): Float {
    val n = minOf(a.size, b.size)
    if (n == 0) return 0f
    var dot = 0.0
    for (i in 0 until n) {
      dot += a[i].toDouble() * b[i].toDouble()
    }
    return dot.toFloat().coerceIn(-1f, 1f)
  }

  fun rgb112ToPngBytes(rgb112: ByteArray?): ByteArray? {
    if (rgb112 == null || rgb112.size < 112 * 112 * 3) return null
    val pixels = IntArray(112 * 112)
    var src = 0
    for (i in pixels.indices) {
      val r = rgb112[src++].toInt() and 0xFF
      val g = rgb112[src++].toInt() and 0xFF
      val b = rgb112[src++].toInt() and 0xFF
      pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
    }
    val bmp = Bitmap.createBitmap(pixels, 112, 112, Bitmap.Config.ARGB_8888)
    val bos = ByteArrayOutputStream()
    bmp.compress(Bitmap.CompressFormat.PNG, 95, bos)
    bmp.recycle()
    return bos.toByteArray()
  }
}

class FaceDatabase(context: Context) {
  companion object {
    private const val TAG = "FaceDatabase"
    private const val DB_FILE_NAME = "enrolled_faces.json"
    private const val MAX_SAMPLES_PER_PERSON = 5
  }

  private val dbFile = File(File(context.filesDir, "face_db").apply { mkdirs() }, DB_FILE_NAME)
  private val lock = Any()
  private val profiles = mutableListOf<EnrolledFaceProfile>()

  init {
    loadFromDisk()
  }

  fun listProfiles(): List<EnrolledFaceProfile> = synchronized(lock) {
    profiles.toList()
  }

  fun enroll(name: String, rawEmbedding: FloatArray, alignedRgb112: ByteArray?): EnrolledFaceProfile {
    val cleanName = name.trim().ifEmpty { "User ${profiles.size + 1}" }
    val normalized = FaceMath.l2Normalize(rawEmbedding)
    val thumbPng = FaceMath.rgb112ToPngBytes(alignedRgb112)
    val now = System.currentTimeMillis()

    return synchronized(lock) {
      val existingIdx = profiles.indexOfFirst { it.name.equals(cleanName, ignoreCase = true) }
      val updated = if (existingIdx >= 0) {
        val prev = profiles[existingIdx]
        val merged = (prev.embeddings + normalized).takeLast(MAX_SAMPLES_PER_PERSON)
        prev.copy(
          embeddings = merged,
          thumbnailPngBytes = thumbPng ?: prev.thumbnailPngBytes,
          updatedAtMs = now,
        ).also { profiles[existingIdx] = it }
      } else {
        EnrolledFaceProfile(
          id = UUID.randomUUID().toString(),
          name = cleanName,
          embeddings = listOf(normalized),
          thumbnailPngBytes = thumbPng,
          updatedAtMs = now,
        ).also { profiles.add(it) }
      }
      saveToDiskLocked()
      updated
    }
  }

  fun delete(profileId: String) {
    synchronized(lock) {
      if (profiles.removeAll { it.id == profileId }) {
        saveToDiskLocked()
      }
    }
  }

  fun clearAll() {
    synchronized(lock) {
      profiles.clear()
      saveToDiskLocked()
    }
  }

  fun match(rawEmbedding: FloatArray, threshold: Float): FaceMatchResult {
    val query = FaceMath.l2Normalize(rawEmbedding)
    val snapshot = synchronized(lock) { profiles.toList() }
    if (snapshot.isEmpty()) {
      return FaceMatchResult(null, null, 0f, false)
    }

    var bestSim = -1f
    var bestProfile: EnrolledFaceProfile? = null

    for (profile in snapshot) {
      var profileBest = -1f
      for (emb in profile.embeddings) {
        val sim = FaceMath.cosineSimilarity(query, emb)
        if (sim > profileBest) profileBest = sim
      }
      if (profileBest > bestSim) {
        bestSim = profileBest
        bestProfile = profile
      }
    }

    val matched = bestProfile != null && bestSim >= threshold
    return FaceMatchResult(
      profileId = if (matched) bestProfile.id else null,
      name = if (matched) bestProfile.name else null,
      similarity = bestSim.coerceAtLeast(0f),
      isMatch = matched,
    )
  }

  private fun saveToDiskLocked() {
    try {
      val root = JSONArray()
      for (p in profiles) {
        val obj = JSONObject()
        obj.put("id", p.id)
        obj.put("name", p.name)
        obj.put("updatedAtMs", p.updatedAtMs)
        p.thumbnailPngBytes?.let {
          obj.put("thumbnailB64", Base64.encodeToString(it, Base64.NO_WRAP))
        }
        val embArray = JSONArray()
        for (emb in p.embeddings) {
          val bb = ByteBuffer.allocate(emb.size * 4).order(ByteOrder.LITTLE_ENDIAN)
          emb.forEach { bb.putFloat(it) }
          embArray.put(Base64.encodeToString(bb.array(), Base64.NO_WRAP))
        }
        obj.put("embeddings", embArray)
        root.put(obj)
      }
      dbFile.writeText(root.toString())
    } catch (e: Exception) {
      Log.e(TAG, "Failed saving face database", e)
    }
  }

  private fun loadFromDisk() {
    synchronized(lock) {
      profiles.clear()
      if (!dbFile.exists()) return
      try {
        val root = JSONArray(dbFile.readText())
        for (i in 0 until root.length()) {
          val obj = root.getJSONObject(i)
          val id = obj.getString("id")
          val name = obj.getString("name")
          val updated = obj.optLong("updatedAtMs", 0L)
          val thumbB64 = obj.optString("thumbnailB64", "")
          val thumb = if (thumbB64.isNotEmpty()) Base64.decode(thumbB64, Base64.NO_WRAP) else null
          val embArray = obj.getJSONArray("embeddings")
          val embs = ArrayList<FloatArray>(embArray.length())
          for (j in 0 until embArray.length()) {
            val bytes = Base64.decode(embArray.getString(j), Base64.NO_WRAP)
            val bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
            val floats = FloatArray(bytes.size / 4) { bb.float }
            embs.add(FaceMath.l2Normalize(floats))
          }
          if (embs.isNotEmpty()) {
            profiles.add(EnrolledFaceProfile(id, name, embs, thumb, updated))
          }
        }
        Log.i(TAG, "Loaded ${profiles.size} enrolled face profiles from disk")
      } catch (e: Exception) {
        Log.e(TAG, "Failed loading face database", e)
      }
    }
  }
}
