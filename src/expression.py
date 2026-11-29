"""Helpers shared by the notebooks: synthetic cartoon faces, two small CNNs, Grad-CAM, three checks of an explanation, and figures.

Import this module before TensorFlow or Keras (it sets two environment variables that only work if TensorFlow is not loaded yet).

Why synthetic faces: the real data set of the 2022 project (FER2013) cannot be downloaded here and its terms do not allow me to
redistribute it (see data/README.md). The faces drawn by this code belong to nobody, show nobody, and come with a *known* answer
to "which part of the picture carries the expression", which lets us test Grad-CAM instead of just looking at it.
"""

import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

import keras
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFilter

tf.get_logger().setLevel("ERROR")

SEED = 42
ASSETS = Path(__file__).resolve().parents[1] / "assets"
SIZE = 48
# The label order of FER2013 (0 = angry ... 6 = neutral), so that real data can be plugged in later.
EXPRESSIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")
SUPER = 4                                   # faces are drawn 4 times larger and shrunk (smooth edges)


def set_seed(seed=SEED):
    keras.utils.set_random_seed(seed)
    tf.config.experimental.enable_op_determinism()


def save_figure(fig, name):
    ASSETS.mkdir(exist_ok=True)
    fig.savefig(ASSETS / name, dpi=110, bbox_inches="tight")


# ---------------------------------------------------------------- synthetic faces
# Base value of each facial parameter for each expression (before the random strength and noise are applied).
#   curve: mouth corners up (+) or down (-)     opening: how open the mouth is        mouth_wide: wider (+) or rounder (-) mouth
#   brow_height: eyebrows up (+) or down (-)    brow_inner: inner ends of the brows up (+) or down (-)
#   eye_open: eyes wider (+) or narrower (-)    tilt: one mouth corner higher than the other, one brow lower (disgust)
BASE = {
    "angry":    dict(curve=-0.25, opening=0.0, mouth_wide=0.0, brow_height=-0.3, brow_inner=-1.0, eye_open=-0.3, tilt=0.0),
    "disgust":  dict(curve=-0.20, opening=0.0, mouth_wide=0.0, brow_height=-0.4, brow_inner=-0.4, eye_open=-0.4, tilt=0.9),
    "fear":     dict(curve=-0.10, opening=0.35, mouth_wide=0.25, brow_height=0.8, brow_inner=0.6, eye_open=0.8, tilt=0.0),
    "happy":    dict(curve=1.00, opening=0.15, mouth_wide=0.0, brow_height=0.0, brow_inner=0.0, eye_open=0.0, tilt=0.0),
    "sad":      dict(curve=-1.00, opening=0.0, mouth_wide=0.0, brow_height=0.1, brow_inner=0.9, eye_open=0.0, tilt=0.0),
    "surprise": dict(curve=0.0, opening=0.9, mouth_wide=-0.3, brow_height=1.0, brow_inner=0.0, eye_open=1.0, tilt=0.0),
    "neutral":  dict(curve=0.0, opening=0.0, mouth_wide=0.0, brow_height=0.0, brow_inner=0.0, eye_open=0.0, tilt=0.0),
}


def draw_face(label, rng):
    """One 48 x 48 grey cartoon face with the expression ``label`` (0..6).
    Returns (image float32 in 0..1, shape (48, 48, 1); mask bool (48, 48) of the pixels that carry the expression: mouth and eyebrows).
    Every face differs in position, size, brightness, background, strength of the expression, noise and blur, and the expression
    parameters are jittered, so that mild expressions look alike (the classes overlap, as in real data)."""
    name = EXPRESSIONS[label]
    s = rng.uniform(0.45, 1.0)                                              # strength of the expression
    p = {k: v * s + rng.normal(0, 0.18) for k, v in BASE[name].items()}
    big = SIZE * SUPER
    cx, cy = big / 2 + rng.uniform(-0.07, 0.07) * big, big / 2 + rng.uniform(-0.07, 0.07) * big
    rx, ry = big * rng.uniform(0.30, 0.38), big * rng.uniform(0.36, 0.44)
    face_value = rng.uniform(0.55, 0.92) * 255
    background = rng.uniform(0.10, 0.50) * 255
    dark = face_value * rng.uniform(0.15, 0.40)

    gradient = np.linspace(-1, 1, big)[None, :] * rng.uniform(-30, 30) + np.linspace(-1, 1, big)[:, None] * rng.uniform(-30, 30)
    canvas = Image.fromarray(np.clip(background + gradient, 0, 255).astype("uint8"), "L")
    draw = ImageDraw.Draw(canvas)
    draw.ellipse([cx - rx, cy - ry, cx + rx, cy + ry], fill=int(face_value))
    mask = Image.new("L", (big, big), 0)
    mask_draw = ImageDraw.Draw(mask)
    width = max(2, int(big * 0.028))

    # eyes and eyebrows
    eye_w, eye_h = 0.13 * rx, 0.07 * ry * (1 + 0.8 * np.clip(p["eye_open"], -0.7, 1.5))
    for side in (-1, 1):
        ex, ey = cx + side * 0.40 * rx, cy - 0.20 * ry
        draw.ellipse([ex - eye_w, ey - eye_h, ex + eye_w, ey + eye_h], fill=int(dark))
        lower = 0.35 * p["tilt"] * ry * 0.3 if side == -1 else 0.0           # disgust: one brow lower
        by = cy - 0.42 * ry - 0.20 * p["brow_height"] * ry + lower
        outer = (ex + side * 0.20 * rx, by + 0.0)
        inner = (ex - side * 0.20 * rx, by - 0.16 * p["brow_inner"] * ry)
        draw.line([outer, inner], fill=int(dark), width=width)
        xs, ys = [outer[0], inner[0]], [outer[1], inner[1]]
        pad = 0.10 * ry
        mask_draw.rectangle([min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad], fill=255)

    # mouth: a curve (smile or frown), optionally open, optionally tilted
    half = 0.32 * rx * (1 + 0.5 * np.clip(p["mouth_wide"], -0.6, 1.0))
    y0 = cy + 0.46 * ry
    k = 0.20 * ry * p["curve"]
    xs = np.linspace(-half, half, 24)
    ys = y0 - k * (xs / half) ** 2 - 0.12 * ry * p["tilt"] * (xs / half)
    draw.line([(cx + x, y) for x, y in zip(xs, ys)], fill=int(dark), width=width)
    opening = 0.12 * ry * np.clip(p["opening"], 0.0, 1.5)
    if opening > 0.8:
        draw.ellipse([cx - half * 0.7, y0 - opening, cx + half * 0.7, y0 + opening], fill=int(dark))
    pad = 0.12 * ry
    mask_draw.rectangle([cx - half - pad, y0 - abs(k) - opening - pad, cx + half + pad, y0 + abs(k) + opening + pad + 0.12 * ry * abs(p["tilt"])], fill=255)

    blur = float(rng.choice([0.0, 0.5, 1.0]))
    if blur:
        canvas = canvas.filter(ImageFilter.GaussianBlur(blur * SUPER))
    small = np.asarray(canvas.resize((SIZE, SIZE), Image.LANCZOS), dtype="float32") / 255.0
    small = np.clip(small + rng.normal(0, 0.04, small.shape), 0, 1).astype("float32")
    small_mask = np.asarray(mask.resize((SIZE, SIZE), Image.BILINEAR)) > 100
    return small[..., None], small_mask


def make_dataset(per_class, split_id, seed=SEED):
    """``per_class`` faces for each of the 7 expressions. ``split_id`` (0 train, 1 validation, 2 test) gives each part its own random numbers,
    so no face of one part can appear in another. Returns images (N, 48, 48, 1), labels (N,), masks (N, 48, 48), in shuffled order."""
    rng = np.random.default_rng([seed, split_id])
    images, labels, masks = [], [], []
    for label in range(len(EXPRESSIONS)):
        for _ in range(per_class):
            image, mask = draw_face(label, rng)
            images.append(image); labels.append(label); masks.append(mask)
    order = rng.permutation(len(labels))
    return np.stack(images)[order], np.array(labels)[order], np.stack(masks)[order]


# ---------------------------------------------------------------- models
def build_legacy_cnn(learning_rate=1e-3, n_classes=7):
    """The network of the 2022 script (two convolution blocks, a dense layer of 32), repaired: input 48 x 48 x 1 (the 2022 script read the
    grey pictures as 3 identical colour channels), learning rate 0.001 (0.01 was too high), integer labels."""
    inputs = keras.Input((SIZE, SIZE, 1))
    x = keras.layers.Conv2D(32, 3, activation="relu", name="conv1")(inputs)
    x = keras.layers.BatchNormalization(name="conv1_bn")(x)
    x = keras.layers.MaxPool2D(name="pool1")(x)
    x = keras.layers.Conv2D(64, 3, activation="relu", name="conv2")(x)
    x = keras.layers.BatchNormalization(name="conv2_bn")(x)
    x = keras.layers.MaxPool2D(name="pool2")(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(32, activation="relu")(x)
    x = keras.layers.BatchNormalization()(x)
    logits = keras.layers.Dense(n_classes, name="logits")(x)
    probs = keras.layers.Softmax(name="probs")(logits)
    model = keras.Model(inputs, probs, name="legacy_cnn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


def build_modern_cnn(learning_rate=1e-3, n_classes=7, filters=(16, 32, 64)):
    """Three blocks of two convolutions with batch normalisation, global average pooling instead of flattening (so every position of the
    last feature map counts equally), dropout. The last convolution is called ``last_conv`` (Grad-CAM reads its output)."""
    inputs = keras.Input((SIZE, SIZE, 1))
    x = inputs
    for block, n_filters in enumerate(filters, start=1):
        for conv in (1, 2):
            last = block == len(filters) and conv == 2
            x = keras.layers.Conv2D(n_filters, 3, padding="same", activation="relu" if last else None, name="last_conv" if last else f"block{block}_conv{conv}")(x)
            if not last:
                x = keras.layers.BatchNormalization(name=f"block{block}_bn{conv}")(x)
                x = keras.layers.Activation("relu")(x)
        if block < len(filters):
            x = keras.layers.MaxPool2D()(x)
    x = keras.layers.GlobalAveragePooling2D()(x)
    x = keras.layers.Dropout(0.3)(x)
    logits = keras.layers.Dense(n_classes, name="logits")(x)
    probs = keras.layers.Softmax(name="probs")(logits)
    model = keras.Model(inputs, probs, name="modern_cnn")
    model.compile(optimizer=keras.optimizers.Adam(learning_rate), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model


# ---------------------------------------------------------------- Grad-CAM and three checks
def grad_cam(model, images, layer_name, class_index=None, logits_name="logits"):
    """Grad-CAM (Selvaraju et al., 2017). For each picture: take the feature maps A_k of the chosen convolution layer, weight each map by
    the average gradient of the class score (the logit, before softmax) with respect to that map, add them up and keep only the positive part.
    ``class_index`` None means the class the model predicts. Returns (maps (N, 48, 48) scaled to 0..1 per picture, predicted classes)."""
    images = np.asarray(images, dtype="float32")
    grad_model = keras.Model(model.inputs, [model.get_layer(layer_name).output, model.get_layer(logits_name).output])
    x = tf.convert_to_tensor(images)
    with tf.GradientTape() as tape:
        features, logits = grad_model(x, training=False)
        predicted = tf.argmax(logits, axis=1)
        chosen = predicted if class_index is None else tf.fill([len(images)], tf.cast(class_index, predicted.dtype))
        score = tf.gather(logits, chosen, batch_dims=1)
    gradients = tape.gradient(score, features)
    weights = tf.reduce_mean(gradients, axis=(1, 2), keepdims=True)
    cam = tf.nn.relu(tf.reduce_sum(weights * features, axis=-1, keepdims=True))
    cam = tf.image.resize(cam, (SIZE, SIZE), method="bilinear")[..., 0].numpy()
    peak = cam.reshape(len(cam), -1).max(axis=1)
    cam = cam / np.maximum(peak, 1e-8)[:, None, None]
    return cam, predicted.numpy()


def mass_inside(cam, masks):
    """Share of the Grad-CAM weight that falls inside the mask, per picture (0 when the map is empty)."""
    total = cam.reshape(len(cam), -1).sum(axis=1)
    inside = (cam * masks).reshape(len(cam), -1).sum(axis=1)
    return np.where(total > 0, inside / np.maximum(total, 1e-12), 0.0)


def map_correlation(maps_a, maps_b):
    """Pearson correlation between two sets of maps, picture by picture (nan when a map is constant)."""
    a = maps_a.reshape(len(maps_a), -1); b = maps_b.reshape(len(maps_b), -1)
    a = a - a.mean(axis=1, keepdims=True); b = b - b.mean(axis=1, keepdims=True)
    denominator = np.sqrt((a * a).sum(axis=1) * (b * b).sum(axis=1))
    return np.where(denominator > 0, (a * b).sum(axis=1) / np.maximum(denominator, 1e-12), np.nan)


def randomize_output_layer(model, seed=SEED):
    """A copy of the model whose last dense layer ("logits") has new random weights (the sanity check of Adebayo et al., 2018:
    an explanation that does not change when the trained weights are destroyed does not explain the model)."""
    clone = keras.models.clone_model(model)
    clone.set_weights(model.get_weights())
    layer = clone.get_layer("logits")
    rng = np.random.default_rng(seed)
    layer.set_weights([rng.normal(0, 0.1, w.shape).astype("float32") for w in layer.get_weights()])
    return clone


def occlude(images, masks, fill=None):
    """Replace the masked pixels of every picture by the mean grey value of that picture (or by ``fill``)."""
    out = images.copy()
    for i in range(len(out)):
        value = images[i].mean() if fill is None else fill
        out[i][masks[i]] = value
    return out


def shifted_masks(masks, seed=SEED, minimum=10):
    """The same masks moved by a random distance (at least ``minimum`` pixels) in a random direction: same area, other place."""
    rng = np.random.default_rng(seed)
    moved = np.empty_like(masks)
    for i in range(len(masks)):
        dy, dx = 0, 0
        while max(abs(dy), abs(dx)) < minimum:
            dy, dx = rng.integers(-14, 15, size=2)
        moved[i] = np.roll(np.roll(masks[i], dy, axis=0), dx, axis=1)
    return moved


# ---------------------------------------------------------------- evaluation
def wilson_interval(correct, total, z=1.96):
    p = correct / total
    centre = (p + z * z / (2 * total)) / (1 + z * z / total)
    half = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / (1 + z * z / total)
    return centre - half, centre + half


def confusion(y_true, y_pred, n_classes=7):
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(y_true, y_pred):
        matrix[int(t), int(p)] += 1
    return matrix


def bootstrap_accuracy_difference(correct_a, correct_b, resamples=2000, seed=SEED):
    rng = np.random.default_rng(seed)
    a, b = np.asarray(correct_a, float), np.asarray(correct_b, float)
    index = rng.integers(0, len(a), size=(resamples, len(a)))
    return a[index].mean(axis=1) - b[index].mean(axis=1)


# ---------------------------------------------------------------- figures
def plot_examples(images, labels, per_class=1, title=None):
    fig, axes = plt.subplots(per_class, 7, figsize=(10, 1.6 * per_class + 0.4), squeeze=False)
    for c in range(7):
        picks = np.where(labels == c)[0][:per_class]
        for r, i in enumerate(picks):
            axes[r][c].imshow(images[i, ..., 0], cmap="gray", vmin=0, vmax=1); axes[r][c].axis("off")
        axes[0][c].set_title(EXPRESSIONS[c], fontsize=9)
    if title:
        fig.suptitle(title, fontsize=10)
    return fig


def plot_confusion(matrix, title):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    share = matrix / matrix.sum(axis=1, keepdims=True)
    ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i in range(7):
        for j in range(7):
            ax.text(j, i, f"{share[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(7)); ax.set_xticklabels(EXPRESSIONS, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(7)); ax.set_yticklabels(EXPRESSIONS, fontsize=8)
    ax.set_xlabel("predicted"); ax.set_ylabel("true"); ax.set_title(title, fontsize=10)
    return fig


def plot_curves(histories):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    for label, h in histories.items():
        axes[0].plot(range(1, len(h["val_loss"]) + 1), h["val_loss"], marker="o", ms=3, label=label)
        axes[1].plot(range(1, len(h["val_accuracy"]) + 1), h["val_accuracy"], marker="o", ms=3, label=label)
    axes[0].set_title("validation loss (lower is better)", fontsize=10); axes[1].set_title("validation accuracy", fontsize=10)
    for ax in axes:
        ax.set_xlabel("epoch"); ax.grid(alpha=.3)
    axes[1].legend(frameon=False, fontsize=8)
    return fig


def plot_gradcam_examples(images, labels, masks, cams, predictions, title, per_class=1):
    """Rows: the face, its Grad-CAM overlay, and the true expression-bearing region (mouth and eyebrows) for one face per class."""
    fig, axes = plt.subplots(3, 7, figsize=(10, 4.8))
    for c in range(7):
        i = np.where((labels == c) & (predictions == c))[0]
        i = i[0] if len(i) else np.where(labels == c)[0][0]
        axes[0][c].imshow(images[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        axes[0][c].set_title(f"{EXPRESSIONS[c]}\n(predicted: {EXPRESSIONS[predictions[i]]})", fontsize=8)
        axes[1][c].imshow(images[i, ..., 0], cmap="gray", vmin=0, vmax=1)
        axes[1][c].imshow(cams[i], cmap="jet", alpha=0.5, vmin=0, vmax=1)
        axes[2][c].imshow(masks[i], cmap="gray")
        for r in range(3):
            axes[r][c].axis("off")
    axes[0][0].text(-0.15, 0.5, "face", transform=axes[0][0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    axes[1][0].text(-0.15, 0.5, "Grad-CAM", transform=axes[1][0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    axes[2][0].text(-0.15, 0.5, "mouth + brows", transform=axes[2][0].transAxes, rotation=90, va="center", ha="right", fontsize=9)
    fig.suptitle(title, fontsize=10)
    return fig


def plot_mean_cams(cams_by_model, labels, predictions):
    """Average Grad-CAM of the correctly classified test faces of each class, one row per model."""
    rows = list(cams_by_model)
    fig, axes = plt.subplots(len(rows), 7, figsize=(10, 1.7 * len(rows) + 0.4), squeeze=False)
    for r, name in enumerate(rows):
        for c in range(7):
            ok = (labels == c) & (predictions[name] == c)
            axes[r][c].imshow(cams_by_model[name][ok].mean(axis=0), cmap="jet", vmin=0, vmax=1)
            axes[r][c].axis("off")
            if r == 0:
                axes[r][c].set_title(EXPRESSIONS[c], fontsize=9)
        axes[r][0].text(-0.1, 0.5, name, transform=axes[r][0].transAxes, rotation=90, va="center", ha="right", fontsize=8)
    return fig


def plot_gradcam_idea():
    """The Grad-CAM recipe as four boxes."""
    fig, ax = plt.subplots(figsize=(9, 2.2)); ax.axis("off")
    steps = ["1. feature maps A\nof the last convolution\n(one small picture per filter)", "2. how much does the class score\nincrease when A_k increases?\n(average gradient = weight w_k)",
             "3. add the maps,\neach times its weight:\nsum of w_k * A_k", "4. keep the positive part\n(ReLU), enlarge to the\npicture size: the heat map"]
    for i, text in enumerate(steps):
        ax.add_patch(plt.Rectangle((i * 2.3, 0), 2.0, 1.4, color="tab:blue" if i < 3 else "tab:orange", alpha=.85))
        ax.text(i * 2.3 + 1.0, 0.7, text, ha="center", va="center", fontsize=7.5, color="white")
        if i < 3:
            ax.annotate("", xy=((i + 1) * 2.3 - 0.02, 0.7), xytext=(i * 2.3 + 2.02, 0.7), arrowprops=dict(arrowstyle="->"))
    ax.set_xlim(-0.1, 9.3); ax.set_ylim(-0.1, 1.5)
    return fig


def plot_checks(names, mass, chance, occlusion_drop, shifted_drop):
    """Left: share of the Grad-CAM weight inside the expression region, against the area of that region (chance).
    Right: accuracy lost when the expression region is hidden, against hiding the same area somewhere else."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2))
    x = np.arange(len(names))
    axes[0].bar(x, [m * 100 for m in mass], 0.5, color="tab:orange")
    axes[0].axhline(chance * 100, color="black", ls="--", lw=1)
    axes[0].text(0.5, chance * 100 + 2, f"chance\n({chance:.0%})", ha="center", va="bottom", fontsize=8)
    axes[0].set_xticks(x); axes[0].set_xticklabels(names, fontsize=8); axes[0].set_ylabel("% of the Grad-CAM weight inside the region")
    axes[0].set_ylim(0, 100)
    axes[1].bar(x - 0.19, [d * 100 for d in occlusion_drop], 0.38, color="tab:red", label="hide mouth + brows")
    axes[1].bar(x + 0.19, [d * 100 for d in shifted_drop], 0.38, color="tab:gray", label="hide the same area elsewhere")
    axes[1].set_xticks(x); axes[1].set_xticklabels(names, fontsize=8); axes[1].set_ylabel("accuracy lost (points)")
    axes[1].set_ylim(0, max(max(occlusion_drop), max(shifted_drop)) * 100 * 1.3)
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    for ax in axes:
        ax.grid(axis="y", alpha=.3)
    return fig
