package com.example.dualcamface.camera

import android.graphics.ImageFormat
import android.media.Image
import java.nio.ByteBuffer

/**
 * Converts Android Camera2 [ImageFormat.YUV_420_888] frames into tightly-packed NV21 byte arrays
 * suitable for offline ML Kit processing while respecting arbitrary HAL row/pixel strides.
 */
object YuvConverter {

  fun requiredNv21Size(width: Int, height: Int): Int = width * height * 3 / 2

  fun yuv420888ToNv21(image: Image, output: ByteArray): ByteArray {
    require(image.format == ImageFormat.YUV_420_888) {
      "Expected YUV_420_888 image, got format=${image.format}"
    }
    val width = image.width
    val height = image.height
    val expectedSize = requiredNv21Size(width, height)
    val nv21 = if (output.size == expectedSize) output else ByteArray(expectedSize)

    val planes = image.planes
    copyYPlane(
      buffer = planes[0].buffer,
      rowStride = planes[0].rowStride,
      pixelStride = planes[0].pixelStride,
      width = width,
      height = height,
      output = nv21,
    )

    copyUvPlanesToNv21(
      uBuffer = planes[1].buffer,
      uRowStride = planes[1].rowStride,
      uPixelStride = planes[1].pixelStride,
      vBuffer = planes[2].buffer,
      vRowStride = planes[2].rowStride,
      vPixelStride = planes[2].pixelStride,
      width = width,
      height = height,
      output = nv21,
      uvOffset = width * height,
    )
    return nv21
  }

  internal fun copyYPlane(
    buffer: ByteBuffer,
    rowStride: Int,
    pixelStride: Int,
    width: Int,
    height: Int,
    output: ByteArray,
  ) {
    val yBuf = buffer.duplicate()
    yBuf.rewind()
    if (pixelStride == 1 && rowStride == width) {
      yBuf.get(output, 0, width * height)
      return
    }
    var dstIndex = 0
    for (row in 0 until height) {
      val rowStart = row * rowStride
      if (pixelStride == 1) {
        yBuf.position(rowStart)
        yBuf.get(output, dstIndex, width)
        dstIndex += width
      } else {
        for (col in 0 until width) {
          output[dstIndex++] = yBuf.get(rowStart + col * pixelStride)
        }
      }
    }
  }

  internal fun copyUvPlanesToNv21(
    uBuffer: ByteBuffer,
    uRowStride: Int,
    uPixelStride: Int,
    vBuffer: ByteBuffer,
    vRowStride: Int,
    vPixelStride: Int,
    width: Int,
    height: Int,
    output: ByteArray,
    uvOffset: Int,
  ) {
    val uBuf = uBuffer.duplicate()
    val vBuf = vBuffer.duplicate()
    uBuf.rewind()
    vBuf.rewind()

    val chromaWidth = width / 2
    val chromaHeight = height / 2
    val uLimit = uBuf.limit()
    val vLimit = vBuf.limit()

    var dstIndex = uvOffset
    for (row in 0 until chromaHeight) {
      val uRowStart = row * uRowStride
      val vRowStart = row * vRowStride
      for (col in 0 until chromaWidth) {
        val vPos = vRowStart + col * vPixelStride
        val uPos = uRowStart + col * uPixelStride
        // NV21 interleaves V then U
        output[dstIndex++] = if (vPos < vLimit) vBuf.get(vPos) else 128.toByte()
        output[dstIndex++] = if (uPos < uLimit) uBuf.get(uPos) else 128.toByte()
      }
    }
  }
}
