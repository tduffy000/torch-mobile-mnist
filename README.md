# PyTorch Mobile `mnist`
A simple (and not super functional) example of writing an Application for Android to perform 
hand-written digit prediction using the very popular MNIST dataset.

<img title="screenshot" src="./images/3_prediction.png" height=350> 

The [MNIST dataset](http://yann.lecun.com/exdb/mnist/) is like the "Hello World" of Deep Learning applications. It contains hand-written single digit characters
and thus provides a reasonable, but not overly difficult, prediction task. The more difficult part (at least for me) is then porting such a model over to an Android device and providing the features to the model. That was the primary goal of this exercise.

## Testing the Android app

The app includes a [trained model](./android/app/src/main/assets/mobile_model.pt) and makes predictions locally. You can test it without Python, a server, or a training run.

### Try it in the emulator

1. Open [Android Studio](https://developer.android.com/studio). On the welcome screen, choose **More Actions → Virtual Device Manager**. If a project is open, use **View → Tool Windows → Device Manager**.
2. Click **▶** beside an existing phone. If the list is empty, [create a virtual device](https://developer.android.com/studio/run/managing-avds) with **+ → Create Virtual Device**. Choose a phone, select an Android 9 (API 28) or newer system image, and click **Finish**. On Apple Silicon, choose an **ARM64** image. Start the phone and wait for its home screen.
3. If **Torch MNIST** is already installed, open it from the app drawer. Otherwise, [drag the debug APK onto the emulator screen](https://developer.android.com/studio/run/emulator-install-add-files). The file is `android/app/build/outputs/apk/debug/app-debug.apk` relative to the repository root. On a fresh checkout, [build the APK](#build-the-apk-on-macos) first.
4. Draw one digit on the black canvas with your mouse or trackpad. Release, then click **Predict**. A digit from 0 to 9 should appear above the buttons.

Try these checks, using **Clear** between drawings.

| Try | What to look for |
| --- | --- |
| Draw a `4` in two strokes, releasing between them. | The first stroke stays visible when you add the second. Try predicting the finished `4`. |
| Draw a large `7` in the center, then a small one near a corner. | Both should usually give the same prediction. |
| Draw a quick diagonal stroke, click **Predict**, then **Clear**. | The stroke should be continuous. Clearing should remove both the drawing and the prediction. |

### Build the APK on macOS

Use JDK 11 and the project's Gradle wrapper. In Android Studio's [SDK Manager](https://developer.android.com/studio/intro/update), install **Android SDK Platform 31** under **SDK Platforms**. Under **SDK Tools**, enable **Show Package Details** and install **Android SDK Build-Tools 30.0.2** and **36.0.0**, **Android SDK Platform-Tools**, and **Android Emulator**.

The project compiles against API 31 even if the virtual phone runs a newer Android version. On Apple Silicon, the Gradle plugin's bundled resource compiler is Intel-only. The commands below use the native `aapt2` from Build-Tools 36.0.0.

Run these commands from the repository root. Skip the Homebrew install if you already have JDK 11, and adjust the paths if you installed Java or the Android SDK elsewhere.

```sh
brew install openjdk@11
export JAVA_HOME="$(brew --prefix openjdk@11)/libexec/openjdk.jdk/Contents/Home"
export ANDROID_HOME="$HOME/Library/Android/sdk"
export AAPT2="$ANDROID_HOME/build-tools/36.0.0/aapt2"
cd android
./gradlew -Pandroid.aapt2FromMavenOverride="$AAPT2" assembleDebug
open -R app/build/outputs/apk/debug/app-debug.apk
```

The last command selects the APK in Finder. Drag it onto the running emulator to install or update the app. Repeat the build and install steps after changing the code or bundled model.

### Run the automated tests

Use the same terminal in `android/` so the variables above are still set. On systems where the bundled resource compiler works, you can omit `-Pandroid.aapt2FromMavenOverride="$AAPT2"` from each Gradle command.

The unit tests check stroke continuity, clipping, grayscale edges, scaling, and centering. They run without an emulator.

```sh
./gradlew -Pandroid.aapt2FromMavenOverride="$AAPT2" testDebugUnitTest
```

For the Android tests, start the emulator or connect an Android phone with USB debugging enabled. Check that the device appears as `device` in the first command's output. If it shows `offline`, wait for the phone to finish booting and check again.

```sh
"$ANDROID_HOME/platform-tools/adb" devices
./gradlew -Pandroid.aapt2FromMavenOverride="$AAPT2" connectedDebugAndroidTest
```

Gradle builds and installs the app and test APKs for this run. The tests simulate touch events, check that clearing removes earlier strokes, and run the bundled model on ten scripted digits at four sizes and positions. These 40 examples check for regressions. They do not measure accuracy on your handwriting.

Look for `BUILD SUCCESSFUL`. Gradle saves the HTML reports locally under `android/app/build/reports/`. Open `tests/testDebugUnitTest/index.html` for unit tests or `androidTests/connected/index.html` for device tests.

## `model`
The classifier uses two convolutional layers followed by two fully connected layers. Training uses the 60,000 MNIST training examples with random rotations, translations and scaling. Evaluation uses the 10,000 unmodified test examples, both before export and after reloading the quantized mobile model. The original training script evaluated on the training split, so its reported accuracy did not measure generalization.

| Model | Correct on the MNIST test split | Accuracy |
| --- | ---: | ---: |
| Previous mobile model `1631154078` | 9,894 / 10,000 | 98.94% |
| Retrained model `1797645314` | 9,944 / 10,000 | 99.44% |
| Retrained mobile model `1797645314` | 9,945 / 10,000 | 99.45% |

Both mobile models were evaluated one image at a time, matching the app's batch size. Accuracy on drawings made in the app can differ from accuracy on MNIST.

To reproduce training and update the Android asset, use Python 3.9 in a virtual environment and run these commands from the repository root.

```sh
python -m pip install -r model/requirements-train.txt
python model/train.py --epochs 15 --lr 0.003 --freeze
sh model/deploy_latest_model.sh
```

The learning rate peaks at 0.003 during the one-cycle schedule. Rebuild and reinstall the app after deploying the model. Each launch copies the bundled asset into app storage to refresh any older copy.

* `model`
    * [`artifacts/`](./model/artifacts) Frozen PyTorch models, both large and quantized for model.
    * [`notebooks/`](./model/notebooks) Jupyter notebooks with testing and sanity checks.
    * [`model.py`](./model/model.py) The model extending `torch.nn.Module` used to predict digits.
    * [`train.py`](./model/train.py) The training script with various hyperparameter arguments.

## `android`
This is the real meat & potatoes, given I've never done this. I followed along with [various](https://github.com/pytorch/android-demo-app/tree/master/ViT4MNIST) [examples](https://github.com/pytorch/android-demo-app/tree/master/PyTorchDemoApp) in the PyTorch Examples [android-demo-app repo](https://github.com/pytorch/android-demo-app).

### Overview
* [`android/app/src/main`](./android/app/src/main/)
    * [`/assets/mobile_model.pt`](./android/app/src/main/assets/) The frozen PyTorch model to deploy.
    * [`/res`](./android/app/src/main/res/) The set of XML files specifying the objects in the Android app.
    * [`/java/io/thomasduffy/torchmnist`](./android/app/src/main/java/io/thomasduffy/torchmnist/)
        * [`/MainActivity.kt`](./android/app/src/main/java/io/thomasduffy/torchmnist/MainActivity.kt) The main entrypoint to the Android app.
        * [`/DigitWriterView.kt`](./android/app/src/main/java/io/thomasduffy/torchmnist/DigitWriterView.kt) The custom `View` to represent the drawing cell.
        * [`/DigitRaster.kt`](./android/app/src/main/java/io/thomasduffy/torchmnist/DigitRaster.kt) Converts the strokes to a normalized 28×28 pixel grid.
        * [`/FileHandler.kt`](./android/app/src/main/java/io/thomasduffy/torchmnist/FileHandler.kt) The class responsible for loading the PyTorch model onto the proper `assets` path.
        * [`/PredictThread.kt`](./android/app/src/main/java/io/thomasduffy/torchmnist/PredictThread.kt) The `Thread` extending class responsible for responding to clicks on the `PREDICT` button.
        * [`/TensorUtils.kt`](./android/app/src/main/java/io/thomasduffy/torchmnist/TensorUtils.kt) Wraps the grid in an input tensor of shape `[1, 1, 28, 28]`.

### Drawing

In order to convert the drawn picture on the face of the screen, we need to provide a `Canvas` and a `Bitmap` in a `View`. To store the pixels the user draws on, we extend the `android.view.View` class and override the `onSizeChanged` (which is called on instantiation) and `onDraw` (which is called when it's rendered), 

```kotlin
class DigitWriterView(ctx: Context, attrs: AttributeSet): View(ctx, attrs) {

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
        canvas.drawPath(path, paint)
    }

}
```

[`DigitWriterView`](./android/app/src/main/java/io/thomasduffy/torchmnist/DigitWriterView.kt) previews the active path as you draw. When you lift your finger, the view draws the finished path onto the bitmap and saves a separate list of points sampled from that path. A tap adds a single point. **Clear** resets both the bitmap and the saved strokes.

For prediction, `DigitRaster` clips strokes to the visible canvas, crops away the empty space and scales the digit proportionally to fit a 20×20 box. It draws continuous strokes with rounded ends, a width of 2.5 pixels and grayscale edges. It shifts the ink toward the center of a 28×28 image using its center of mass, limiting the shift to keep all strokes visible. Finally, it normalizes pixel intensities using the training mean of 0.1307 and standard deviation of 0.3081.

Once our custom View works, we can add it to our `XML` file to specify its formatting on the screen
```xml
<io.thomasduffy.torchmnist.DigitWriterView
    android:id="@+id/digitWriterView"
    android:layout_width="350dp"
    android:layout_height="0dp"
    android:layout_marginTop="191dp"
    android:layout_marginBottom="28dp"
    app:layout_constraintBottom_toTopOf="@+id/prediction"
    app:layout_constraintLeft_toLeftOf="parent"
    app:layout_constraintRight_toRightOf="parent"
    app:layout_constraintTop_toTopOf="parent" />
```
and then it's accessible in our `MainActivity.kt` which is the main entrypoint for the app,
```kotlin
class MainActivity : AppCompatActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        setContentView(R.layout.activity_main)

        val path = FileHandler.assetFilePath(this,"mobile_model.pt")
        val mModule = Module.load(path)

        val predictionView = findViewById<TextView>(R.id.prediction)
        val drawView = findViewById<DigitWriterView>(R.id.digitWriterView)
        val predictButton = findViewById<Button>(R.id.predictButton)
    }
}
```

### Resources
- [Kotlin Training](https://developer.android.com/codelabs/advanced-android-kotlin-training-canvas?hl=en&continue=https%3A%2F%2Fcodelabs.developers.google.com%2F%3Fcat%3Dandroid#0)
- [Getting Started with constraintLayout](https://www.raywenderlich.com/9193-constraintlayout-tutorial-for-android-getting-started)
- [Google Constraint Layout](https://developer.android.com/training/constraint-layout)
- [PyTorch 1.9.0 Object Detection Example](https://github.com/pytorch/android-demo-app/blob/master/ObjectDetection/app/src/main/java/org/pytorch/demo/objectdetection/MainActivity.java)
