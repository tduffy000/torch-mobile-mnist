package io.thomasduffy.torchmnist

import android.content.Context
import java.io.File

object FileHandler {
    fun assetFilePath(ctx: Context, assetName: String): String {
        // Module.load needs a file. Refresh it on launch so upgrades use the bundled model.
        val file = File(ctx.filesDir, assetName)
        ctx.assets.open(assetName).use { input ->
            file.outputStream().use { output -> input.copyTo(output) }
        }
        return file.absolutePath
    }
}
