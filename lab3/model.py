"""Small CNN and identical preprocessing for training and prediction."""
import numpy as np
import torch
from PIL import Image, ImageOps
from torch import nn

CLASSES = list(range(10))


def preprocess(image):
    """Center a bright digit on a dark 28x28 canvas; accept either polarity."""
    image = image.convert("L")
    array = np.asarray(image)
    border = np.concatenate([array[0], array[-1], array[:, 0], array[:, -1]])
    if np.median(border) > 127:
        image = ImageOps.invert(image)
    array = np.asarray(image)
    y, x = np.where(array > 50)
    if len(x):
        image = image.crop((int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1))
    scale = 20 / max(image.size)
    image = image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))),
                         Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28))
    canvas.paste(image, ((28 - image.width) // 2, (28 - image.height) // 2))
    return np.asarray(canvas, dtype=np.float32)[None] / 255.0


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(32 * 7 * 7, 64), nn.ReLU(),
            nn.Dropout(0.25), nn.Linear(64, 10),
        )

    def forward(self, images):
        return self.layers(images)
