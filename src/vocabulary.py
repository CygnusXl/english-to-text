"""Character set and label encoding for the CTC recognizer.

Index 0 is reserved for the CTC blank, so real characters start at 1.
Characters outside CHARS are dropped when a transcription is encoded.
"""

from __future__ import annotations

import string

CHARS = string.ascii_letters + string.digits + " .,;:!?'\"-()&/"
BLANK = 0
NUM_CLASSES = len(CHARS) + 1  # +1 for the blank

char_to_idx = {c: i + 1 for i, c in enumerate(CHARS)}
idx_to_char = {i + 1: c for i, c in enumerate(CHARS)}


def encode(text: str) -> list[int]:
    """Text -> label indices (unknown characters are skipped)."""
    return [char_to_idx[c] for c in text if c in char_to_idx]


def decode(indices) -> str:
    """Label indices -> text (blank and unknown indices are skipped)."""
    return "".join(idx_to_char.get(int(i), "") for i in indices)
