package com.fastconv.android

import androidx.compose.material3.ExperimentalMaterial3ExpressiveApi
import androidx.compose.material3.MaterialExpressiveTheme
import androidx.compose.runtime.Composable

/**
 * Material 3 Expressive theme. The expressive entry point is still
 * experimental in `material3:1.5.0-alpha04`, hence the explicit opt-in.
 */
@OptIn(ExperimentalMaterial3ExpressiveApi::class)
@Composable
fun FastconvTheme(content: @Composable () -> Unit) {
    MaterialExpressiveTheme(content = content)
}
