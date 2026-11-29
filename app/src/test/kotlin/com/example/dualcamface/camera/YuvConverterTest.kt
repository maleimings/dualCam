package com.example.dualcamface.camera

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test
import java.nio.ByteBuffer

class YuvConverterTest {

  @Test
  fun requiredNv21Size_matchesFormula() {
    assertEquals(640 * 480 * 3 / 2, YuvConverter.requiredNv21Size(640, 480))
    assertEquals(1280 * 720 * 3 / 2, YuvConverter.requiredNv21Size(1280, 720))
  }

  @Test
  fun copyYPlane_andUvPlanes_handlesPaddedRowStrideAndSemiPlanarPixelStride() {
    val width = 4
    val height = 2
    val output = ByteArray(YuvConverter.requiredNv21Size(width, height))

    // Y plane with rowStride = 6 (2 padding bytes per row)
    val yRaw = byteArrayOf(
      1, 2, 3, 4, 99, 99,
      5, 6, 7, 8, 99, 99,
    )
    YuvConverter.copyYPlane(
      buffer = ByteBuffer.wrap(yRaw),
      rowStride = 6,
      pixelStride = 1,
      width = width,
      height = height,
      output = output,
    )

    // Semi-planar UV (pixelStride = 2, chromaWidth = 2, chromaHeight = 1)
    val uRaw = byteArrayOf(10, 0, 20)
    val vRaw = byteArrayOf(30, 0, 40)
    YuvConverter.copyUvPlanesToNv21(
      uBuffer = ByteBuffer.wrap(uRaw),
      uRowStride = 4,
      uPixelStride = 2,
      vBuffer = ByteBuffer.wrap(vRaw),
      vRowStride = 4,
      vPixelStride = 2,
      width = width,
      height = height,
      output = output,
      uvOffset = width * height,
    )

    // Expected: Y=[1..8], then NV21 interleaved VU=[30, 10, 40, 20]
    assertArrayEquals(
      byteArrayOf(1, 2, 3, 4, 5, 6, 7, 8, 30, 10, 40, 20),
      output,
    )
  }
}
