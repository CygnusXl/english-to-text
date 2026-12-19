"""Optional NLP step: fix near-miss words in the recognizer's output. Runs fully offline.

Uses SymSpell (edit-distance lookup against an English word-frequency list shipped with the
`symspellpy` package). A word is only changed when it is not in the dictionary, is at least
`min_len` letters long, and a dictionary word is within `max_edit_distance` edits.

This can also *hurt*: names, abbreviations and rare words get "corrected" into common ones.
Always compare CER/WER with and without it (`python -m src.evaluate` prints both) before
turning it on by default.
"""

from __future__ import annotations

import re
from typing import Callable

_TOKEN = re.compile(r"[A-Za-z']+|[^A-Za-z']+")


class TextCorrector:
    def __init__(self, max_edit_distance: int = 2, min_len: int = 4):
        from importlib import resources

        from symspellpy import SymSpell

        self.max_edit_distance = max_edit_distance
        self.min_len = min_len
        self.sym = SymSpell(max_dictionary_edit_distance=max_edit_distance, prefix_length=7)
        dictionary = resources.files("symspellpy") / "frequency_dictionary_en_82_765.txt"
        self.sym.load_dictionary(str(dictionary), term_index=0, count_index=1)

    def _fix_word(self, word: str) -> str:
        if len(word) < self.min_len or word.lower() in self.sym.words:
            return word
        from symspellpy import Verbosity

        hits = self.sym.lookup(word.lower(), Verbosity.CLOSEST, max_edit_distance=self.max_edit_distance)
        if not hits:
            return word
        fixed = hits[0].term
        return fixed.capitalize() if word[0].isupper() else fixed

    def __call__(self, text: str) -> str:
        return "".join(self._fix_word(t) if t[0].isalpha() else t for t in _TOKEN.findall(text))


def load_corrector() -> Callable[[str], str] | None:
    """Return a corrector, or None if `symspellpy` is not installed."""
    try:
        return TextCorrector()
    except ImportError:
        return None
