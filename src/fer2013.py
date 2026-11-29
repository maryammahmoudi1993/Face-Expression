"""Loaders for the real FER2013 data, in the two layouts that exist. They are **not** used by the notebooks (the data cannot be downloaded
in the environment where this project was written, and its terms do not let me redistribute it; see data/README.md). They are tested here
on tiny synthetic files in the same layouts, so that you can plug real data into the models of ``expression.py``:

    images, labels, usage = load_fer2013_csv("fer2013.csv")          # Kaggle csv: columns emotion, pixels, Usage
    images, labels = load_fer2013_folders("FER2013/train")           # folders angry/, disgust/, ... with png files

Both return images as float32 in 0..1 of shape (N, 48, 48, 1) and integer labels in the order of ``expression.EXPRESSIONS``.
"""

import csv
from pathlib import Path

import numpy as np
from PIL import Image

EXPRESSIONS = ("angry", "disgust", "fear", "happy", "sad", "surprise", "neutral")   # 0..6, the order of the Kaggle csv


def load_fer2013_csv(path):
    """Read the Kaggle file ``fer2013.csv`` (each row: emotion 0..6, 2304 pixel values separated by spaces, Usage). Returns (images, labels, usage)."""
    images, labels, usage = [], [], []
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            pixels = np.array(row["pixels"].split(), dtype="float32")
            if pixels.size != 48 * 48:
                raise ValueError(f"expected 2304 pixel values, found {pixels.size}")
            images.append(pixels.reshape(48, 48, 1) / 255.0)
            labels.append(int(row["emotion"]))
            usage.append(row["Usage"])
    return np.stack(images).astype("float32"), np.array(labels), np.array(usage)


def load_fer2013_folders(root):
    """Read a folder with one sub-folder per expression (the layout described in the 2022 README). Returns (images, labels)."""
    images, labels = [], []
    for label, name in enumerate(EXPRESSIONS):
        for path in sorted((Path(root) / name).glob("*.png")):
            picture = Image.open(path).convert("L")
            if picture.size != (48, 48):
                raise ValueError(f"{path} is {picture.size}, expected 48 x 48")
            images.append(np.asarray(picture, dtype="float32")[..., None] / 255.0)
            labels.append(label)
    if not images:
        raise FileNotFoundError(f"no png files found below {root}")
    return np.stack(images), np.array(labels)
