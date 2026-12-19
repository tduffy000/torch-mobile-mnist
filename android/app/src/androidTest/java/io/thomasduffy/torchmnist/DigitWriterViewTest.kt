package io.thomasduffy.torchmnist

import android.os.SystemClock
import android.view.LayoutInflater
import android.view.MotionEvent
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.*
import org.junit.Test
import org.junit.runner.RunWith
import java.util.concurrent.FutureTask

@RunWith(AndroidJUnit4::class)
class DigitWriterViewTest {
    @Test
    fun predictionKeepsSeparateStrokesUntilClear() {
        val instrumentation = InstrumentationRegistry.getInstrumentation()
        val test = FutureTask {
            val layout = LayoutInflater.from(instrumentation.targetContext)
                .inflate(R.layout.activity_main, null)
            val view = layout.findViewById<DigitWriterView>(R.id.digitWriterView)
            view.layout(0, 0, 280, 280)
            checkStrokes(view)
        }
        instrumentation.runOnMainSync(test)
        test.get()
    }

    private fun checkStrokes(view: DigitWriterView) {
        fun stroke(x: Float, withMove: Boolean) {
            val start = SystemClock.uptimeMillis()
            fun send(action: Int, y: Float) {
                val event = MotionEvent.obtain(start, SystemClock.uptimeMillis(), action, x, y, 0)
                try {
                    view.onTouchEvent(event)
                } finally {
                    event.recycle()
                }
            }
            send(MotionEvent.ACTION_DOWN, 25f)
            if (withMove) send(MotionEvent.ACTION_MOVE, 145f)
            send(MotionEvent.ACTION_UP, 255f)
        }

        fun pixels(): FloatArray {
            val tensor = TensorUtils.convertToTensor(view.getPoints(), view.height, view.width)
            assertArrayEquals(longArrayOf(1, 1, 28, 28), tensor.shape())
            return tensor.dataAsFloatArray
        }

        stroke(45f, withMove = true)
        val first = view.getPoints().single().toList()
        assertTrue(first.isNotEmpty())
        stroke(235f, withMove = true)
        assertEquals(first, view.getPoints()[0])
        assertNotSame(view.getPoints()[0], view.getPoints()[1])
        val both = pixels()
        for (y in 4..23) {
            assertTrue(both[y * 28 + 6] > 0)
            assertTrue(both[y * 28 + 21] > 0)
            assertTrue(both[y * 28 + 14] < 0)
        }

        view.clear()
        assertTrue(view.getPoints().isEmpty())
        stroke(235f, withMove = false)
        // A single stroke should now be centered, even if the swipe had no move events.
        val single = pixels()
        for (y in 4..23) {
            assertTrue(single[y * 28 + 6] < 0)
            assertTrue(single[y * 28 + 21] < 0)
            assertTrue(single[y * 28 + 14] > 0)
        }
    }
}
