"""Fast checks of the helpers (no real data, no download)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PIL import Image

from src import expression as ex      # noqa: E402  (must come before TensorFlow)
from src import fer2013               # noqa: E402


def test_dataset_is_reproducible_balanced_and_in_range():
    a = ex.make_dataset(4, 0)
    b = ex.make_dataset(4, 0)
    assert a[0].shape == (28, 48, 48, 1) and a[0].dtype == np.float32
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and np.array_equal(a[2], b[2])
    assert np.bincount(a[1]).tolist() == [4] * 7
    assert a[0].min() >= 0.0 and a[0].max() <= 1.0
    assert a[2].dtype == bool and 0.03 < a[2].mean() < 0.35        # the expression region is a part of the picture, not all of it


def test_splits_share_no_picture():
    train, val, test = (ex.make_dataset(10, s)[0].reshape(70, -1) for s in (0, 1, 2))
    keys = lambda x: {row.tobytes() for row in x}
    assert not (keys(train) & keys(val)) and not (keys(train) & keys(test)) and not (keys(val) & keys(test))


def test_models_have_the_right_shapes():
    for build, layer in ((ex.build_legacy_cnn, "conv2_bn"), (ex.build_modern_cnn, "last_conv")):
        model = build()
        assert model.output_shape == (None, 7)
        probs = model.predict(np.zeros((3, 48, 48, 1), dtype="float32"), verbose=0)
        assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-5)
        cam, predicted = ex.grad_cam(model, np.random.default_rng(0).random((3, 48, 48, 1)), layer)
        assert cam.shape == (3, 48, 48) and cam.min() >= 0.0 and cam.max() <= 1.0 + 1e-6 and predicted.shape == (3,)


def test_grad_cam_matches_the_hand_calculation():
    """A model small enough to work out by hand: a 1 x 1 convolution that copies the picture, average pooling, then a dense layer
    that reads class 0 with weight 1 and class 1 with weight -1. For class 0 every position has the same gradient (1 / number of positions),
    so Grad-CAM must equal the picture itself (its positive part) divided by its maximum."""
    import keras
    inputs = keras.Input((6, 6, 1))
    x = keras.layers.Conv2D(1, 1, use_bias=False, kernel_initializer="ones", name="last_conv")(inputs)
    x = keras.layers.GlobalAveragePooling2D()(x)
    logits = keras.layers.Dense(2, use_bias=False, name="logits")(x)
    model = keras.Model(inputs, keras.layers.Softmax()(logits))
    model.get_layer("logits").set_weights([np.array([[1.0, -1.0]], dtype="float32")])
    image = np.random.default_rng(1).random((1, 6, 6, 1)).astype("float32")
    cam, _ = ex.grad_cam(model, image, "last_conv", class_index=0)
    # the map is enlarged to 48 x 48 (bilinear); compare at the 6 x 6 resolution through the same enlargement of the expected map
    import tensorflow as tf
    expected = tf.image.resize(image, (48, 48), method="bilinear")[0, ..., 0].numpy()
    expected = expected / expected.max()                                        # the map is scaled to 0..1 after the enlargement
    assert np.allclose(cam[0], expected, atol=1e-5)
    negative, _ = ex.grad_cam(model, image, "last_conv", class_index=1)       # the other class has negative weights: nothing positive remains
    assert negative.max() == 0.0


def test_check_helpers():
    masks = np.zeros((2, 48, 48), dtype=bool); masks[:, 10:20, 10:20] = True
    cam = np.zeros((2, 48, 48), dtype="float32"); cam[0, 10:20, 10:20] = 1.0; cam[1, 30:40, 30:40] = 1.0
    assert ex.mass_inside(cam, masks).tolist() == [1.0, 0.0]
    assert np.allclose(ex.map_correlation(cam, cam)[:2], 1.0)
    images = np.ones((2, 48, 48, 1), dtype="float32") * 0.5; images[:, 12:14, 12:14, 0] = 1.0
    hidden = ex.occlude(images, masks)
    assert np.allclose(hidden[:, 10:20, 10:20], images.mean(axis=(1, 2, 3))[:, None, None, None])
    moved = ex.shifted_masks(masks)
    assert moved.sum() == masks.sum() and not (moved & masks).all()
    assert ex.confusion([0, 1, 1], [0, 1, 0]).tolist()[:2] == [[1, 0, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0, 0]]
    low, high = ex.wilson_interval(850, 1000)
    assert 0.82 < low < 0.85 < high < 0.88


def test_randomized_copy_changes_the_logits_but_not_the_original():
    model = ex.build_legacy_cnn()
    before = model.get_layer("logits").get_weights()[0].copy()
    other = ex.randomize_output_layer(model)
    assert np.array_equal(model.get_layer("logits").get_weights()[0], before)
    assert not np.array_equal(other.get_layer("logits").get_weights()[0], before)


def test_fer2013_loaders_on_tiny_synthetic_files(tmp_path):
    rng = np.random.default_rng(0)
    pixels = rng.integers(0, 256, size=(3, 2304))
    with open(tmp_path / "fer2013.csv", "w") as handle:
        handle.write("emotion,pixels,Usage\n")
        for k, row in enumerate(pixels):
            handle.write(f"{k},{' '.join(map(str, row))},{'Training' if k < 2 else 'PrivateTest'}\n")
    images, labels, usage = fer2013.load_fer2013_csv(tmp_path / "fer2013.csv")
    assert images.shape == (3, 48, 48, 1) and labels.tolist() == [0, 1, 2] and usage.tolist() == ["Training", "Training", "PrivateTest"]
    assert np.allclose(images[0, ..., 0].ravel(), pixels[0] / 255.0)
    for name in ("angry", "happy"):
        (tmp_path / "train" / name).mkdir(parents=True)
        for k in range(2):
            Image.fromarray(rng.integers(0, 256, size=(48, 48)).astype("uint8")).save(tmp_path / "train" / name / f"{k}.png")
    folder_images, folder_labels = fer2013.load_fer2013_folders(tmp_path / "train")
    assert folder_images.shape == (4, 48, 48, 1) and folder_labels.tolist() == [0, 0, 3, 3]
    with pytest.raises(FileNotFoundError):
        fer2013.load_fer2013_folders(tmp_path / "nothing")
