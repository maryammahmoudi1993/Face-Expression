# About the 2022 files in this folder

These files are kept exactly as they were written (November 2022). Nothing in them was changed; they are the "then" of the "then versus now" comparison in the main README.

| File | What it is |
|---|---|
| `README.md` | the original description |
| `face_expresion.py` | one script: reads the FER2013 pictures from a folder, defines a small convolutional network with 7 outputs, trains it for 30 epochs with augmentation, plots the curves and saves `face_detection.h5` |

The FER2013 data themselves are **not** in this repository and are not used by the new code (see [`../data/README.md`](../data/README.md)).

## What I notice in it today

I checked each point by reading the code or by running a few lines; points I could not run are marked.

1. **The face detection never runs.** The function `face_detection` (MTCNN) is defined but never called (it appears only in its own `def` line), and `load_data` does no resizing either, although the original README says it "resizes ... and applies face detection". The pictures go to the network as they are. (If it had been called, the crop `img[x:x+w, y:y+h]` would take rows from the *column* coordinate x, and a new `MTCNN()` would be built for every picture.)
2. **The test set is used as the validation set.** `validation_data=(x_test, y_test)`: every epoch is scored on the test pictures, and the curves are labelled "test accuracy". There is no separate validation set, so any decision taken from the curves (when to stop, which settings) uses the test data. The model saved is the one of the last epoch.
3. **The learning-rate decay does nothing today.** `Adam(learning_rate=0.01, decay=0.0008)`: in the Keras 3.15 used for this repository the argument `decay` only produces the warning "Argument `decay` is no longer supported and will be ignored" (checked), so training ran at a constant 0.01, a high rate for Adam with batch normalisation.
4. **Memory.** Every picture is read as 3 colour channels (`cv2.imread`) although the pictures are grey, divided by 255 and kept as float64 (55 kB per picture). For the usual folder version of FER2013 (about 28,700 training and 7,200 test pictures; I could not check these counts here) that is about 2 GB in RAM.
5. **Windows-only paths** (`FER2013\train\\*\\*`, `split('\\')`), so the script does not run on Linux or macOS; the time message says "Total time of face detection" although no detection happens, and `begin` is a global started before the loading.
6. **No seed, no confusion matrix, no per-class numbers.** Only the overall accuracy curve was looked at, so the weak classes of this data set (a very small "disgust" class and noisy labels, see the README of the new code) could not be seen.
7. **Smaller things:** the output file is called `face_detection.h5` (it is an expression classifier) and uses the legacy HDF5 format; `ImageDataGenerator` is deprecated in current Keras.

Checked and fine: `LabelBinarizer` gives 7 columns for 7 classes (alphabetical order), which matches the 7 softmax units and `categorical_crossentropy`; batch normalisation and augmentation are sensible ideas for this data.
