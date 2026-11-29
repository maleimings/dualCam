package com.example.dualcamface.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.ui.graphics.Color

private val DarkVisionColorScheme = darkColorScheme(
  primary = Color(0xFF22D3EE),
  onPrimary = Color(0xFF041016),
  secondary = Color(0xFF34D399),
  onSecondary = Color(0xFF041610),
  background = Color(0xFF060B14),
  onBackground = Color(0xFFF8FAFC),
  surface = Color(0xFF0F172A),
  onSurface = Color(0xFFF8FAFC),
  error = Color(0xFFEF4444),
)

@Composable
fun DualCamFaceTheme(
  content: @Composable () -> Unit,
) {
  MaterialTheme(
    colorScheme = DarkVisionColorScheme,
    typography = Typography,
    content = content,
  )
}
