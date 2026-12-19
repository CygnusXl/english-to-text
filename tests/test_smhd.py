"""Tests for the SMHD preparation code, on a synthetic page (computer-drawn text, not real handwriting)."""

import cv2
import numpy as np
import pytest

pytest.importorskip("scipy")

from src.metrics import corpus_cer, corpus_wer  # noqa: E402
from src.smhd import clean_label, segment_n_lines, split_of, trim_columns  # noqa: E402

N_LINES = 6


def make_page(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    page = np.full((1200, 900), 255, np.uint8)
    for i in range(N_LINES):
        cv2.putText(page, f"line number {i} of the page", (60, 140 + i * 160),
                    cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 1.6, 30, 3, cv2.LINE_AA)
    gradient = np.linspace(0.8, 1.0, page.shape[1], dtype=np.float32)[None, :]
    page = np.clip(page * gradient + rng.normal(0, 3, page.shape), 0, 255).astype(np.uint8)
    return page


def test_segment_n_lines_finds_each_line_in_order():
    bounds = segment_n_lines(make_page(), N_LINES)
    assert bounds is not None and len(bounds) == N_LINES
    for i, (y0, y1) in enumerate(bounds):
        assert y0 < y1
        assert y0 <= 140 + i * 160 - 20 <= y1  # the line's text lies inside its range
    assert [b[0] for b in bounds] == sorted(b[0] for b in bounds)


def test_segment_n_lines_gives_up_when_it_cannot_find_n_lines():
    assert segment_n_lines(np.full((600, 500), 255, np.uint8), 5) is None
    assert segment_n_lines(make_page(), 0) is None


def test_clean_label_modes():
    assert clean_label("it can # make a  person", "strip") == "it can make a person"
    assert clean_label("it can # make", "skip-lines") is None
    assert clean_label("acc#ordingly .", "strip") == "acc ordingly ."
    assert clean_label("   ", "strip") is None


def test_split_is_stable_and_by_page():
    assert split_of("0007") == split_of("0007")
    assert {split_of(f"{i:04d}") for i in range(1, 200)} == {"train", "val", "test"}


def test_trim_columns_removes_empty_margins():
    crop = np.full((60, 1000), 230, np.uint8)
    crop[20:40, 400:600] = 20
    trimmed = trim_columns(crop, pad=10)
    assert 200 <= trimmed.shape[1] <= 240


def test_corpus_metrics_weight_by_length():
    refs, hyps = ["abcdefghij", "ab"], ["abcdefghij", "xx"]
    assert corpus_cer(refs, hyps) == pytest.approx(2 / 12)  # not the mean of 0.0 and 1.0
    assert corpus_wer(["a b c d", "e"], ["a b c d", "x"]) == pytest.approx(1 / 5)
