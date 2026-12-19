package io.thomasduffy.torchmnist

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Test
import org.junit.runner.RunWith
import org.pytorch.IValue
import org.pytorch.Module

@RunWith(AndroidJUnit4::class)
class MobileModelTest {
    // One example per digit, with coordinates expressed as percentages of the drawing size.
    private fun path(vararg xy: Int) = xy.toList().chunked(2).map { it[0] to it[1] }

    private val digits = listOf(
        listOf(path(50,0, 30,5, 17,25, 15,60, 25,90, 50,100, 70,90, 84,55, 82,25, 70,5, 50,0)),
        listOf(path(50,0, 50,100)),
        listOf(path(15,20, 35,3, 56,0, 74,8, 80,22, 70,42, 15,100, 88,100)),
        listOf(path(15,10, 45,0, 70,5, 78,20, 67,38, 42,48, 68,50, 81,68, 77,87, 59,100, 27,96, 15,89)),
        listOf(path(55,0, 10,63, 87,63), path(65,10, 65,100)),
        listOf(path(80,0, 25,0, 20,45, 50,39, 72,45, 82,65, 75,86, 50,100, 20,90)),
        listOf(path(75,0, 46,12, 21,42, 16,70, 26,93, 46,100, 71,92, 78,70, 65,50, 42,46, 18,62)),
        listOf(path(10,0, 90,0, 36,100)),
        listOf(path(55,48, 25,25, 25,10, 45,0, 66,4, 75,18, 62,38, 26,64, 20,78, 30,95,
            53,100, 75,92, 80,75, 55,48)),
        listOf(path(75,28, 62,6, 41,0, 20,13, 14,35, 28,52, 50,55, 75,34, 75,10, 65,75, 55,100))
    )

    @Test
    fun bundledModelRecognizesDigitsAtDifferentSizesAndPositions() {
        val context = InstrumentationRegistry.getInstrumentation().targetContext
        val model = Module.load(FileHandler.assetFilePath(context, "mobile_model.pt"))
        val placements = listOf(Triple(100, 100, 200), Triple(40, 30, 120),
            Triple(200, 250, 140), Triple(20, 20, 360))
        try {
            for ((x, y, size) in placements) {
                for ((digit, drawing) in digits.withIndex()) {
                    val strokes = drawing.map { stroke ->
                        stroke.map { (u, v) -> (x + size * u / 100f) to (y + size * v / 100f) }
                    }
                    val input = TensorUtils.convertToTensor(strokes, 400, 400)
                    val scores = model.forward(IValue.from(input)).toTensor().dataAsFloatArray
                    val prediction = scores.indices.maxByOrNull { scores[it] }
                    assertEquals("At ($x, $y) with size $size", digit, prediction)
                }
            }
        } finally {
            model.destroy()
        }
    }
}
