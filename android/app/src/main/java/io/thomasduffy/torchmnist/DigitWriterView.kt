package io.thomasduffy.torchmnist

import android.content.Context
import android.graphics.*
import android.util.AttributeSet
import android.view.MotionEvent
import android.view.View
import android.view.ViewConfiguration
import androidx.core.content.res.ResourcesCompat

private const val STROKE_WIDTH = 12f

class DigitWriterView(ctx: Context, attrs: AttributeSet): View(ctx, attrs) {

    private lateinit var extraCanvas: Canvas
    private lateinit var extraBitmap: Bitmap

    private var motionTouchEventX = 0f
    private var motionTouchEventY = 0f

    private var currentX = 0f
    private var currentY = 0f

    private val touchTolerance = ViewConfiguration.get(ctx).scaledTouchSlop

    private val bgColor = ResourcesCompat.getColor(resources, R.color.black, null)
    private val drawColor = ResourcesCompat.getColor(resources, R.color.teal_200, null)

    private val allPoints = mutableListOf<List<Pair<Float, Float>>>()

    private val paint = Paint().apply {
        color = drawColor
        // Smooth edges
        isAntiAlias = true
        // downsampling
        isDither = true
        style = Paint.Style.STROKE // default: FILL
        strokeJoin = Paint.Join.ROUND // default: MITER
        strokeCap = Paint.Cap.ROUND // default: Butt
        strokeWidth = STROKE_WIDTH
    }

    private val path = Path()

    override fun onSizeChanged(w: Int, h: Int, oldw: Int, oldh: Int) {
        super.onSizeChanged(w, h, oldw, oldh)
        if (::extraBitmap.isInitialized) extraBitmap.recycle()
        extraBitmap = Bitmap.createBitmap(w, h, Bitmap.Config.ARGB_8888)
        extraCanvas = Canvas(extraBitmap)
        clear()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        canvas.drawBitmap(extraBitmap, 0f, 0f, null)
        // Preview the active stroke until it is committed on finger lift.
        canvas.drawPath(path, paint)
    }

    // finger presses down
    private fun touchStart() {
        path.reset()
        currentX = motionTouchEventX
        currentY = motionTouchEventY
    }

    private fun extendPath(x: Float, y: Float) {
        if (path.isEmpty) path.moveTo(currentX, currentY)
        path.quadTo(currentX, currentY, x, y)
    }

    // finger moves
    private fun touchMove() {
        val dx = Math.abs(motionTouchEventX - currentX)
        val dy = Math.abs(motionTouchEventY - currentY)
        if (dx >= touchTolerance || dy >= touchTolerance) {
            extendPath((motionTouchEventX + currentX) / 2, (motionTouchEventY + currentY) / 2)
            currentX = motionTouchEventX
            currentY = motionTouchEventY

            invalidate()
        }
    }

    // finger comes up
    private fun touchUp() {
        if (path.isEmpty && currentX == motionTouchEventX && currentY == motionTouchEventY) {
            extraCanvas.drawPoint(currentX, currentY, paint)
            allPoints.add(listOf(currentX to currentY))
        } else {
            // Finish the curve at the actual lift position, even after a fast swipe.
            extendPath(motionTouchEventX, motionTouchEventY)
            extraCanvas.drawPath(path, paint)

            // Path.approximate returns triples of distance fraction, x and y.
            val samples = path.approximate(0.5f)
            allPoints.add(List(samples.size / 3) { i ->
                samples[3 * i + 1] to samples[3 * i + 2]
            })
        }
        path.reset()
        invalidate()
    }

    fun getPoints(): List<List<Pair<Float, Float>>> {
        return allPoints
    }

    fun clear() {
        path.reset()
        allPoints.clear()
        extraCanvas.drawColor(bgColor)
        invalidate()
    }

    override fun onTouchEvent(event: MotionEvent): Boolean {
        motionTouchEventX = event.x
        motionTouchEventY = event.y

        when (event.action) {
            MotionEvent.ACTION_DOWN -> touchStart()
            MotionEvent.ACTION_MOVE -> touchMove()
            MotionEvent.ACTION_UP -> touchUp()
            MotionEvent.ACTION_CANCEL -> {
                path.reset()
                invalidate()
            }
        }

        return true
    }

}
