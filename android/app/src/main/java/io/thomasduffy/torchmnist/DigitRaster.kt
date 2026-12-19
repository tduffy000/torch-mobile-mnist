package io.thomasduffy.torchmnist

import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.roundToInt
import kotlin.math.sqrt

internal object DigitRaster {
    const val SIZE = 28
    private const val CENTER = (SIZE - 1) / 2f
    private const val INK_SIZE = 20
    private const val MARGIN = (SIZE - INK_SIZE) / 2
    private const val WIDTH = 2.5f
    private const val MEAN = 0.1307f
    private const val STD = 0.3081f

    private data class Line(val x0: Float, val y0: Float, val x1: Float, val y1: Float)

    // Keep only the visible part of a swipe, including when the finger leaves the view.
    private fun clip(a: Pair<Float, Float>, b: Pair<Float, Float>, w: Int, h: Int): Line? {
        val dx = b.first - a.first
        val dy = b.second - a.second
        var start = 0f
        var end = 1f
        fun limit(origin: Float, delta: Float, edge: Int): Boolean {
            if (delta == 0f) return origin >= 0 && origin < edge
            val t0 = -origin / delta
            val t1 = (edge - origin) / delta
            start = maxOf(start, minOf(t0, t1))
            end = minOf(end, maxOf(t0, t1))
            return start <= end
        }
        if (!limit(a.first, dx, w) || !limit(a.second, dy, h)) return null
        return Line(a.first + start * dx, a.second + start * dy,
                    a.first + end * dx, a.second + end * dy)
    }

    fun render(strokes: List<List<Pair<Float, Float>>>, h: Int, w: Int): FloatArray {
        val output = FloatArray(SIZE * SIZE) { -MEAN / STD }
        if (w <= 0 || h <= 0) return output

        val lines = mutableListOf<Line>()
        for (stroke in strokes) {
            if (stroke.size == 1) clip(stroke[0], stroke[0], w, h)?.let(lines::add)
            for (i in 1 until stroke.size) clip(stroke[i - 1], stroke[i], w, h)?.let(lines::add)
        }
        if (lines.isEmpty()) return output

        // Scale both axes together so the ink, including round caps, fits a 20x20 box.
        val left = lines.minOf { minOf(it.x0, it.x1) }
        val right = lines.maxOf { maxOf(it.x0, it.x1) }
        val top = lines.minOf { minOf(it.y0, it.y1) }
        val bottom = lines.maxOf { maxOf(it.y0, it.y1) }
        val scale = (INK_SIZE - WIDTH) / maxOf(right - left, bottom - top, 1f)
        fun x(px: Float) = CENTER + (px - (left + right) / 2) * scale
        fun y(py: Float) = CENTER + (py - (top + bottom) / 2) * scale

        val ink = FloatArray(output.size)
        for (line in lines) {
            paint(ink, x(line.x0), y(line.y0), x(line.x1), y(line.y1))
        }

        // Center by ink mass. Limit the shift to the padding so no strokes are lost.
        var mx = 0f
        var my = 0f
        val mass = ink.sum()
        if (mass == 0f) return output
        for (i in ink.indices) {
            mx += (i % SIZE) * ink[i]
            my += (i / SIZE) * ink[i]
        }
        fun shift(moment: Float) = (CENTER - moment / mass).roundToInt().coerceIn(-MARGIN, MARGIN)
        val offset = shift(my) * SIZE + shift(mx)
        for (i in ink.indices) {
            if (ink[i] > 0f) output[i + offset] = (ink[i] - MEAN) / STD
        }
        return output
    }

    private fun paint(ink: FloatArray, x0: Float, y0: Float, x1: Float, y1: Float) {
        val dx = x1 - x0
        val dy = y1 - y0
        val lengthSquared = dx * dx + dy * dy
        val edge = WIDTH / 2 + 0.5f
        fun bounds(a: Float, b: Float): IntRange {
            val low = ceil(minOf(a, b) - edge).toInt()
            val high = floor(maxOf(a, b) + edge).toInt()
            return maxOf(MARGIN, low)..minOf(SIZE - MARGIN - 1, high)
        }

        // Fade the outer pixel by its distance from the closest point on the line.
        for (y in bounds(y0, y1)) for (x in bounds(x0, x1)) {
            val t = if (lengthSquared == 0f) 0f else
                (((x - x0) * dx + (y - y0) * dy) / lengthSquared).coerceIn(0f, 1f)
            val u = x - (x0 + t * dx)
            val v = y - (y0 + t * dy)
            val coverage = (edge - sqrt(u * u + v * v)).coerceIn(0f, 1f)
            val i = y * SIZE + x
            ink[i] = maxOf(ink[i], coverage)
        }
    }
}
