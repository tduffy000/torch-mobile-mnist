package io.thomasduffy.torchmnist

import org.junit.Assert.*
import org.junit.Test
import kotlin.math.abs

class DigitRasterTest {
    private fun render(vararg strokes: List<Pair<Float, Float>>): FloatArray {
        val tensor = TensorUtils.convertToTensor(strokes.toList(), h = 560, w = 280)
        assertArrayEquals(longArrayOf(1, 1, 28, 28), tensor.shape())
        // Undo the training normalization to check the actual grayscale image.
        val pixels = tensor.dataAsFloatArray
        for (i in pixels.indices) {
            pixels[i] = pixels[i] * 0.3081f + 0.1307f
            assertTrue(pixels[i] in -0.00001f..1.00001f)
        }
        return pixels
    }

    @Test
    fun separateStrokesStayContinuousWithoutJoining() {
        val ink = render(listOf(0f to 0f, 0f to 200f), listOf(200f to 200f, 200f to 0f))
        for (y in 4..23) {
            assertTrue(ink[y * 28 + 5] > 0f)
            assertTrue(ink[y * 28 + 22] > 0f)
            assertEquals(0f, ink[y * 28 + 13], 0.00001f)
        }
    }

    @Test
    fun translationAndScaleDoNotChangeTheInput() {
        val four = listOf(10f to 20f, 0f to 40f, 20f to 40f)
        val bar = listOf(15f to 20f, 15f to 50f)
        fun move(stroke: List<Pair<Float, Float>>) = stroke.map { (x, y) ->
            (x * 5 + 100) to (y * 5 + 270)
        }
        assertArrayEquals(render(four, bar), render(move(four), move(bar)), 0.00001f)
    }

    @Test
    fun diagonalKeepsItsAspectRatioOnTallCanvas() {
        val ink = render(listOf(50f to 250f, 250f to 450f))
        for (i in 5..22) assertTrue(ink[i * 28 + i] > 0.9f)
        assertTrue(ink.any { it in 0.05f..0.95f })
        assertTrue(ink.indices.filter { ink[it] > 0.01f }.all {
            it % 28 in 4..23 && it / 28 in 4..23
        })
    }

    @Test
    fun asymmetricDigitIsCenteredByMass() {
        val ink = render(listOf(0f to 0f, 0f to 200f, 150f to 200f))
        val x = ink.indices.sumOf { (it % 28) * ink[it].toDouble() } / ink.sum()
        val y = ink.indices.sumOf { (it / 28) * ink[it].toDouble() } / ink.sum()
        assertTrue(abs(x - 13.5) <= 0.5)
        assertTrue(abs(y - 13.5) <= 0.5)
    }

    @Test
    fun emptyAndOffscreenStrokesStayBlankAndTapsStaySmall() {
        assertTrue(render(emptyList(), listOf(-10f to 100f)).all { abs(it) < 0.00001f })
        val dot = listOf(15f to 45f)
        assertArrayEquals(render(dot), render(dot + dot), 0.00001f)
        assertTrue(render(dot).count { it > 0.01f } in 1..16)
    }

    @Test
    fun edgeCrossingsAreClippedBeforeScaling() {
        val start = 200f to 50f
        assertArrayEquals(render(listOf(start, 280f to 130f)),
            render(listOf(start, 400f to 250f)), 0.00001f)
    }
}
