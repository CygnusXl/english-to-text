"""Turn one cropped text line into the fixed-size array the recognizer reads.

Input: a grayscale uint8 crop with a light background and dark ink, exactly what
`src.line_detection.crop_line` returns and what the training data looks like.
Output: float32 array [IMG_H, IMG_W], ink = high values (0..1).
"""

from __future__ import annotations

import cv2
import numpy as np

IMG_H = 64
IMG_W = 1024


def normalize_line(gray: np.ndarray, height: int = IMG_H, width: int = IMG_W) -> np.ndarray:
    """Resize to a fixed height, stretch contrast, pad the right side with paper, scale to 0..1.

    The width follows the aspect ratio. A line that would be wider than `width` is squeezed
    horizontally to fit, rather than cut off.
    """
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    new_w = min(width, max(1, int(round(w * height / max(h, 1)))))
    line = cv2.resize(gray, (new_w, height), interpolation=cv2.INTER_AREA)

    # Contrast stretch so faint pencil and dark pen end up on a similar scale.
    lo, hi = np.percentile(line, (1, 99))
    if hi - lo >= 20:
        line = np.clip((line.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)

    canvas = np.full((height, width), 255, dtype=np.uint8)
    canvas[:, :new_w] = line
    return (255 - canvas).astype(np.float32) / 255.0
