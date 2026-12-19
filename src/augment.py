"""Training-time augmentation that imitates messy handwriting and phone photos.

All functions work on uint8 grayscale line images (white paper, dark ink).
"""

from __future__ import annotations

import random

import cv2
import numpy as np


def augment(gray: np.ndarray) -> np.ndarray:
    """Randomly shear, rotate, stretch, thicken/thin, blur, shade and add noise to one line."""
    h, w = gray.shape
    img = gray.copy()

    if random.random() < 0.7:  # slant
        shear = random.uniform(-0.3, 0.3)
        m = np.float32([[1, shear, -shear * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)

    if random.random() < 0.5:  # small rotation
        m = cv2.getRotationMatrix2D((w / 2, h / 2), random.uniform(-2, 2), 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=255)

    if random.random() < 0.5:  # horizontal stretch (uneven letter widths)
        fx = random.uniform(0.8, 1.2)
        img = cv2.resize(img, (max(8, int(w * fx)), h), interpolation=cv2.INTER_AREA)

    if random.random() < 0.4:  # thicker or thinner strokes
        kernel = np.ones((2, 2), np.uint8)
        img = cv2.erode(img, kernel) if random.random() < 0.5 else cv2.dilate(img, kernel)

    if random.random() < 0.5:  # blur
        img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.3, 1.2))

    if random.random() < 0.5:  # uneven lighting
        gradient = np.linspace(random.uniform(0.7, 1.0), random.uniform(0.9, 1.1), img.shape[1])
        img = np.clip(img.astype(np.float32) * gradient[None, :], 0, 255).astype(np.uint8)

    if random.random() < 0.5:  # sensor noise and contrast
        noise = np.random.normal(0, random.uniform(2, 10), img.shape)
        alpha = random.uniform(0.7, 1.2)
        img = np.clip(img.astype(np.float32) * alpha + noise, 0, 255).astype(np.uint8)

    return img
