# Android drops earlier strokes from the model input

**Open** · Found by inspecting commit `64fb2ff` · Device verification pending

When someone draws a digit in multiple strokes, the canvas shows the whole
digit, but the model receives only the last stroke. A two-stroke 4 can reach
the classifier as a single vertical line. The effect on accuracy is unmeasured.

## How to reproduce

1. Run the Android app in the debugger and tap **Clear**.
2. Draw a long vertical stroke on the left side of the canvas. Lift your finger.
3. Draw a second vertical stroke on the right side and lift your finger.
4. Set a breakpoint on [the call to `convertToTensor`](../../android/app/src/main/java/io/thomasduffy/torchmnist/PredictThread.kt#L19).
   Tap **Predict** and inspect `points` before conversion.

**Expected** — The two entries contain the left and right strokes respectively.
The expression `points[0] === points[1]` evaluates to `false`.

**Predicted from the code** — Both entries reference the right stroke.
The identity check returns `true`. After resuming, the `locs` line in Logcat
should contain only right-hand columns (`index % 28 >= 14`). The predicted
digit alone cannot tell you whether the first stroke survived.

## Cause

[`touchUp()`](../../android/app/src/main/java/io/thomasduffy/torchmnist/DigitWriterView.kt#L90)
appends the mutable `pointSegment` list to `allPoints`. The next
[`touchStart()`](../../android/app/src/main/java/io/thomasduffy/torchmnist/DigitWriterView.kt#L62)
clears that same list. As the finger moves, every saved reference sees the
new coordinates. The bitmap retains the earlier drawing independently.

[`TensorUtils`](../../android/app/src/main/java/io/thomasduffy/torchmnist/TensorUtils.kt#L25)
sets each sampled pixel to `FILLED`. Processing the same stroke twice therefore
produces the same 28 × 28 input as processing it once.

## Suggested fix and regression test

Save a snapshot in `touchUp()` with `allPoints.add(pointSegment.toMutableList())`.

In an Android test, send down, move and up events for each of the two strokes
above, moving far enough to exceed the view's touch tolerance. Copy the first
stroke's coordinates before starting the second. Verify that the first entry
still equals that nonempty copy afterward, the two entries are distinct objects,
and the tensor has filled pixels in both halves. Tap **Clear**, draw only the
right stroke, and verify that the left half is blank.
