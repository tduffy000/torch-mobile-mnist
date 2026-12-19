package io.thomasduffy.torchmnist

import org.pytorch.Tensor

object TensorUtils {
    fun convertToTensor(points: List<List<Pair<Float, Float>>>, h: Int, w: Int): Tensor {
        val size = DigitRaster.SIZE.toLong()
        return Tensor.fromBlob(DigitRaster.render(points, h, w), longArrayOf(1, 1, size, size))
    }
}
