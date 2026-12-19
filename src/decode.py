"""CTC decoding and the inference entry point used by the app.

`load_for_inference` is the function `src/recognizer.py` expects: it returns a callable that
takes grayscale line crops (uint8, white background) and returns one string per crop.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from src.model import CRNN
from src.preprocess import normalize_line
from src.vocabulary import BLANK, decode

BATCH_SIZE = 16


def greedy_decode(logits: torch.Tensor) -> list[str]:
    """logits [T, B, C] -> B strings: most likely class per step, repeats merged, blanks removed."""
    best = logits.argmax(-1).transpose(0, 1).cpu()  # [B, T]
    results = []
    for sequence in best:
        previous, kept = BLANK, []
        for index in sequence.tolist():
            if index != previous and index != BLANK:
                kept.append(index)
            previous = index
        results.append(decode(kept))
    return results


def save_checkpoint(path: str, model: CRNN, **extra) -> None:
    """Save weights plus the settings needed to rebuild the model for inference."""
    from src.preprocess import IMG_H, IMG_W
    from src.vocabulary import CHARS

    torch.save({"model": model.state_dict(), "charset": CHARS, "img_h": IMG_H, "img_w": IMG_W, **extra}, path)


def load_model(checkpoint_path: str, device: str = "cpu") -> CRNN:
    state = torch.load(checkpoint_path, map_location=device)
    weights = state["model"] if isinstance(state, dict) and "model" in state else state
    if isinstance(state, dict) and "charset" in state:
        from src.vocabulary import CHARS

        if state["charset"] != CHARS:
            raise ValueError("Checkpoint was trained with a different character set than src/vocabulary.py")
    model = CRNN().to(device)
    model.load_state_dict(weights)
    return model.eval()


def load_for_inference(
    checkpoint_path: str, device: str = "cpu", correct: bool = False
) -> Callable[[list[np.ndarray]], list[str]]:
    """Build the recognizer: line crops in, text out.

    correct=True adds the optional SymSpell word-correction step (needs `symspellpy`).
    """
    model = load_model(checkpoint_path, device)
    corrector = None
    if correct:
        from src.correct import load_corrector

        corrector = load_corrector()

    @torch.no_grad()
    def recognize(crops: list[np.ndarray]) -> list[str]:
        texts: list[str] = []
        for start in range(0, len(crops), BATCH_SIZE):
            batch = np.stack([normalize_line(c) for c in crops[start:start + BATCH_SIZE]])
            x = torch.from_numpy(batch)[:, None].to(device)
            texts += greedy_decode(model(x))
        return [corrector(t) for t in texts] if corrector else texts

    return recognize
