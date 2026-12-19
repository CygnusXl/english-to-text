"""Context-aware word correction and text tidy-up. Reference version of site/js/context.js.

Stage A, `tidy_lines`: spacing around punctuation, "i" -> "I", capital letters (rules only).
Stage B, `ContextFixer`: for each word that is not in the dictionary, the closest dictionary words
(edit distance <= 2) are re-scored by a small masked language model (DistilBERT, uncased) that sees the
neighbouring words and lines. A candidate wins only if its score beats the original word by a margin.

    score = log P(word | context) - lam_edit * edit_distance + lam_freq * log(word frequency)

The settings below were chosen on the IAM and SMHD *validation* lines only and scored once on the test
lines (see docs/grammar_fix.md). Needs: pip install onnxruntime symspellpy numpy
"""

from __future__ import annotations

import math
import re
import unicodedata
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LM_MODEL = ROOT / "site" / "lm" / "distilbert-mlm-quantized.onnx"
LM_VOCAB = ROOT / "site" / "lm" / "vocab.txt"
DICTIONARY = ROOT / "site" / "data" / "frequency_dictionary_en_82_765.txt"

_TOKEN = re.compile(r"[A-Za-z']+|[^A-Za-z']+")
_CONTRACTION = re.compile(r"(?<=\w)\s*'\s*(?=(?:s|t|d|m|re|ve|ll)\b)", re.I)


# ---- Stage A: rules ---------------------------------------------------------------------------

def detok(text: str) -> str:
    """Spacing only: none before , . ; : ! ? ) and none after ( ; contractions glued back together."""
    text = re.sub(r"\s+([,.;:!?)])", r"\1", text)
    text = re.sub(r"([(])\s+", r"\1", text)
    text = _CONTRACTION.sub("'", text)
    return re.sub(r"\s+", " ", text).strip()


def tidy_lines(lines: list[str]) -> list[str]:
    """detok, a lone "i" becomes "I", a capital starts the text and every sentence. Line structure is kept."""
    out, start = [], True
    for line in lines:
        text = re.sub(r"\bi\b(?=$|[\s',.;:!?)])", "I", detok(line))
        chars = list(text)
        for k, ch in enumerate(chars):
            if ch.isalpha():
                if start:
                    chars[k] = ch.upper()
                start = False
            elif ch in ".!?":
                start = True
        out.append("".join(chars))
    return out


# ---- WordPiece tokenizer (uncased BERT vocabulary) --------------------------------------------

class WordPiece:
    def __init__(self, vocab_path: Path = LM_VOCAB):
        words = [w.rstrip("\n") for w in open(vocab_path, encoding="utf-8")]
        self.vocab = {w: i for i, w in enumerate(words)}
        self.unk, self.cls, self.sep, self.mask = (self.vocab[x] for x in ("[UNK]", "[CLS]", "[SEP]", "[MASK]"))

    @staticmethod
    def basic(text: str) -> list[str]:
        text = unicodedata.normalize("NFD", text.lower())
        text = "".join(c for c in text if unicodedata.category(c) != "Mn")
        out, cur = [], ""
        for c in text:
            if c.isspace():
                if cur:
                    out.append(cur)
                cur = ""
            elif unicodedata.category(c).startswith("P") or (ord(c) < 128 and not c.isalnum()):
                if cur:
                    out.append(cur)
                cur = ""
                out.append(c)
            else:
                cur += c
        if cur:
            out.append(cur)
        return out

    def word(self, w: str) -> list[int]:
        if len(w) > 100:
            return [self.unk]
        ids, start = [], 0
        while start < len(w):
            end, found = len(w), None
            while start < end:
                piece = ("##" if start else "") + w[start:end]
                if piece in self.vocab:
                    found = self.vocab[piece]
                    break
                end -= 1
            if found is None:
                return [self.unk]
            ids.append(found)
            start = end
        return ids

    def encode(self, text: str) -> list[int]:
        ids: list[int] = []
        for w in self.basic(text):
            ids += self.word(w)
        return ids


# ---- Stage B ----------------------------------------------------------------------------------

class ContextFixer:
    def __init__(self, ctx=14, k=6, lam_edit=5.0, lam_freq=0.1, delta=1.0, min_len=3, skip_names=True, threads=2):
        import onnxruntime as ort
        from symspellpy import SymSpell

        self.sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        self.sym.load_dictionary(str(DICTIONARY), term_index=0, count_index=1)
        self.total = sum(self.sym.words.values())
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(LM_MODEL), options, providers=["CPUExecutionProvider"])
        self.tok = WordPiece()
        self.ctx, self.k, self.lam_edit, self.lam_freq = ctx, k, lam_edit, lam_freq
        self.delta, self.min_len, self.skip_names = delta, min_len, skip_names

    def candidates(self, word: str) -> list[tuple[str, int]]:
        from symspellpy import Verbosity

        hits = self.sym.lookup(word, Verbosity.ALL, max_edit_distance=2)
        hits = sorted(hits, key=lambda h: (h.distance, -h.count))[: self.k]
        return [(h.term, h.distance) for h in hits]

    def _log_prob(self, sequences: list[list[int]], targets: list[tuple[int, int]]) -> list[float]:
        width = max(len(s) for s in sequences)
        ids = np.zeros((len(sequences), width), np.int64)
        attention = np.zeros_like(ids)
        for i, s in enumerate(sequences):
            ids[i, : len(s)] = s
            attention[i, : len(s)] = 1
        logits = self.session.run(None, {"input_ids": ids, "attention_mask": attention})[0]
        out = []
        for i, (pos, true) in enumerate(targets):
            z = logits[i, pos].astype(np.float64)
            z -= z.max()
            out.append(float(z[true] - math.log(np.exp(z).sum())))
        return out

    def lm_scores(self, left: str, names: list[str], right: str) -> list[float]:
        """Pseudo log-likelihood, left to right: mask a word piece and the pieces after it, read off its probability."""
        L = self.tok.encode(left)[-self.ctx:]
        R = self.tok.encode(right)[: self.ctx]
        sequences, targets, owner = [], [], []
        for index, name in enumerate(names):
            pieces = self.tok.encode(name)
            p0 = 1 + len(L)
            for j, true in enumerate(pieces):
                seq = [self.tok.cls] + L + pieces + R + [self.tok.sep]
                for q in range(p0 + j, p0 + len(pieces)):
                    seq[q] = self.tok.mask
                sequences.append(seq)
                targets.append((p0 + j, true))
                owner.append(index)
        scores = [0.0] * len(names)
        for a in range(0, len(sequences), 16):
            values = self._log_prob(sequences[a:a + 16], targets[a:a + 16])
            for v, o in zip(values, owner[a:a + 16]):
                scores[o] += v
        return scores

    @staticmethod
    def _sentence_start(toks: list[str], ti: int, lines: list[str], li: int) -> bool:
        before = "".join(toks[:ti]).strip()
        if before:
            return before[-1] in ".!?"
        return li == 0 or lines[li - 1].rstrip()[-1:] in ".!?"

    def fix_lines(self, lines: list[str], return_changes: bool = False):
        """Fix the out-of-dictionary words of a text given as lines. Capitalised words in mid-sentence (names) are left alone."""
        text_lines = [detok(l) for l in lines]
        changes, out = [], []
        for li, line in enumerate(text_lines):
            toks = _TOKEN.findall(line)
            new = list(toks)
            for ti, t in enumerate(toks):
                if not t[0].isalpha() or "'" in t or len(t) < self.min_len or t.lower() in self.sym.words:
                    continue
                if self.skip_names and t[0].isupper() and not self._sentence_start(toks, ti, text_lines, li):
                    continue
                cands = self.candidates(t.lower())
                if not cands:
                    continue
                names = [t.lower()] + [c for c, _ in cands]
                edits = [0] + [d for _, d in cands]
                left, right = "".join(toks[:ti]), "".join(toks[ti + 1:])
                if li > 0:
                    left = text_lines[li - 1] + " " + left
                if li + 1 < len(text_lines):
                    right = right + " " + text_lines[li + 1]
                lm = self.lm_scores(left.lower(), names, right.lower())
                freq = [math.log(self.sym.words.get(n, 1) / self.total) for n in names]
                score = [lm[i] - self.lam_edit * edits[i] + self.lam_freq * freq[i] for i in range(len(names))]
                best = max(range(1, len(names)), key=lambda i: score[i])
                if score[best] - score[0] > self.delta:
                    word = names[best]
                    word = word.upper() if t.isupper() and len(t) > 1 else word.capitalize() if t[0].isupper() else word
                    new[ti] = word
                    changes.append((t, word))
            out.append("".join(new))
        return (out, changes) if return_changes else out
