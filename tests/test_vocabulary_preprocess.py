"""Tests for the character set and the line normalisation the recognizer relies on."""

import numpy as np

from src.preprocess import IMG_H, IMG_W, normalize_line
from src.vocabulary import BLANK, CHARS, NUM_CLASSES, decode, encode


def test_roundtrip():
    text = "Hello, World 42 (it's fine) - & ok?"
    assert decode(encode(text)) == text


def test_unknown_characters_are_dropped_and_blank_is_zero():
    assert BLANK == 0
    assert encode("a#b") == encode("ab")
    assert all(i >= 1 for i in encode(CHARS))
    assert NUM_CLASSES == len(CHARS) + 1


def test_normalize_line_shape_range_and_padding():
    line = np.full((90, 600), 255, np.uint8)
    line[30:60, 100:500] = 40  # a dark stroke
    out = normalize_line(line)
    assert out.shape == (IMG_H, IMG_W) and out.dtype == np.float32
    assert 0.0 <= out.min() and out.max() <= 1.0
    assert out[:, -50:].max() == 0.0  # right padding is paper (ink = high values)
    assert out.max() > 0.5  # the stroke survived


def test_very_wide_line_is_squeezed_not_cut():
    line = np.full((40, 6000), 255, np.uint8)
    line[10:30, 5900:5990] = 30  # ink at the far right end
    out = normalize_line(line)
    assert out.shape == (IMG_H, IMG_W)
    assert out[:, -80:].max() > 0.5


def test_blank_line_does_not_crash():
    out = normalize_line(np.full((50, 300), 255, np.uint8))
    assert out.shape == (IMG_H, IMG_W) and out.max() == 0.0
