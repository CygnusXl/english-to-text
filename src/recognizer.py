"""Bridge between the app and the trained CRNN-CTC line recognizer.

The recognizer itself lives in model.py, vocabulary.py and decode.py. Until a
trained checkpoint exists, load_recognizer() returns None and the app shows the
segmentation results only. It never returns fake text.

src/decode.py provides

    load_for_inference(checkpoint_path: str, device: str, correct: bool = False)
        -> Callable[[list[np.ndarray]], list[str]]

which takes grayscale line crops (uint8, white background) and returns one
decoded string per crop. correct=True adds the optional SymSpell word-correction
step (src/correct.py), which needs the `symspellpy` package.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

CHECKPOINT_PATH = Path("checkpoints/best.pt")

Recognizer = Callable[[list[np.ndarray]], list[str]]


def load_recognizer(checkpoint_path: Path = CHECKPOINT_PATH, correct: bool = False) -> Recognizer | None:
    """Return a recognizer, or None when no trained model (or no torch) is available."""
    if not Path(checkpoint_path).exists():
        return None
    try:
        import torch

        from src.decode import load_for_inference
    except ImportError:
        return None

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_for_inference(str(checkpoint_path), device, correct=correct)
