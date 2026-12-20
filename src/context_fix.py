"""Context-aware word correction and text tidy-up. Reference version of site/js/context.js.

Stage A, `tidy_lines`: spacing around punctuation, "i" -> "I", capital letters (rules only).
Stage B, `ContextFixer`: a small masked language model (DistilBERT, uncased) that sees the neighbouring words
and lines re-scores candidates. A candidate wins only if its score beats the original word by a margin.
Three passes, each on the output of the one before:

  1. unknown words: close dictionary words, and splits into 2-3 common words ("isnoone" -> "is no one")
  2. rare words (dictionary rank >= 12000, such as "jour"): close, more common words
  3. common words that are single word pieces: one masked pass, alternatives one edit away ("four" -> "your")

    score = log P(word | context) - lam_edit * edit_distance - lam_split * spaces + lam_freq * log(word frequency)

The settings were chosen on the IAM and SMHD *validation* lines only (see docs/grammar_fix.md).
Needs: pip install onnxruntime symspellpy numpy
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

DEFAULTS = dict(
    ctx=14, k=6,
    lam_edit=5.0, lam_freq=0.1, delta=1.0, min_len=3, skip_names=True,              # unknown words
    lam_split=3.0, split_min_len=5, split_top=3, common_words=30000,                # splitting
    rare_rank=12000, rare_lam_edit=3.0, rare_lam_freq=0.1, rare_delta=6.0,          # rare words
    rw_lam_edit=2.0, rw_lam_freq=0.3, rw_delta=6.0, rw_k=8,                         # common words
)


def apply_replacements(line: str, marks: list, reps: list) -> tuple[str, list]:
    """reps: (start, end, new_text, original_text), ascending and not overlapping. marks: (start, end, original)."""
    out, pos, shift = [], 0, 0
    new_marks = []
    for start, end, text, original in reps:
        out.append(line[pos:start])
        out.append(text)
        pos = end
    out.append(line[pos:])

    def moved(index: int) -> int:
        return sum(len(t) - (e - s) for s, e, t, _ in reps if e <= index)

    for s, e, original in marks:
        new_marks.append((s + moved(s), e + moved(s), original))
    delta = 0
    for start, end, text, original in reps:
        new_marks.append((start + delta, start + delta + len(text), original))
        delta += len(text) - (end - start)
    return "".join(out), sorted(new_marks)


class ContextFixer:
    def __init__(self, threads=2, **options):
        import onnxruntime as ort
        from symspellpy import SymSpell

        self.o = {**DEFAULTS, **options}
        self.sym = SymSpell(max_dictionary_edit_distance=2, prefix_length=7)
        self.sym.load_dictionary(str(DICTIONARY), term_index=0, count_index=1)
        self.total = sum(self.sym.words.values())
        self.rank, self.common = {}, set()
        for i, line in enumerate(open(DICTIONARY, encoding="utf-8")):
            word = line.split()[0]
            self.rank[word] = i
            if i < self.o["common_words"]:
                self.common.add(word)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(LM_MODEL), so, providers=["CPUExecutionProvider"])
        self.tok = WordPiece()

    # -- language model
    def _run(self, sequences):
        width = max(len(s) for s in sequences)
        ids = np.zeros((len(sequences), width), np.int64)
        attention = np.zeros_like(ids)
        for i, s in enumerate(sequences):
            ids[i, : len(s)] = s
            attention[i, : len(s)] = 1
        return self.session.run(None, {"input_ids": ids, "attention_mask": attention})[0]

    @staticmethod
    def _log_softmax(z):
        z = z.astype(np.float64)
        z -= z.max()
        return z - math.log(np.exp(z).sum())

    def lm_scores(self, left: str, names: list[str], right: str) -> list[float]:
        """Pseudo log-likelihood, left to right: mask a word piece and the pieces after it, read off its probability."""
        L = self.tok.encode(left)[-self.o["ctx"]:]
        R = self.tok.encode(right)[: self.o["ctx"]]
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
            logits = self._run(sequences[a:a + 16])
            for i, (pos, true) in enumerate(targets[a:a + 16]):
                scores[owner[a + i]] += float(self._log_softmax(logits[i, pos])[true])
        return scores

    # -- helpers
    @staticmethod
    def _sentence_start(toks: list[str], ti: int, lines: list[str], li: int) -> bool:
        before = "".join(toks[:ti]).strip()
        if before:
            return before[-1] in ".!?"
        return li == 0 or lines[li - 1].rstrip()[-1:] in ".!?"

    def _context(self, toks, ti, lines, li):
        left, right = "".join(toks[:ti]), "".join(toks[ti + 1:])
        if li > 0:
            left = lines[li - 1] + " " + left
        if li + 1 < len(lines):
            right = right + " " + lines[li + 1]
        return left.lower(), right.lower()

    @staticmethod
    def _case(original: str, word: str) -> str:
        if original.isupper() and len(original) > 1:
            return word.upper()
        return word.capitalize() if original[0].isupper() else word

    def candidates(self, word: str, max_distance: int = 2, k: int | None = None, only=None) -> list[tuple[str, int]]:
        from symspellpy import Verbosity

        hits = [h for h in self.sym.lookup(word, Verbosity.ALL, max_edit_distance=max_distance) if h.term != word]
        if only:
            hits = [h for h in hits if only(h.term)]
        hits = sorted(hits, key=lambda h: (h.distance, -h.count))[: k or self.o["k"]]
        return [(h.term, h.distance) for h in hits]

    def splits(self, word: str) -> list[str]:
        ok = lambda p: p in self.common and (len(p) >= 2 or p in ("a", "i"))
        found = []
        for i in range(1, len(word)):
            a = word[:i]
            if ok(a) and ok(word[i:]):
                found.append([a, word[i:]])
            for j in range(i + 1, len(word)):
                b, c = word[i:j], word[j:]
                if ok(a) and ok(b) and ok(c):
                    found.append([a, b, c])
        found.sort(key=lambda parts: -sum(math.log(self.sym.words[p] / self.total) for p in parts))
        return [" ".join(p) for p in found[: self.o["split_top"]]]

    def _flog(self, word: str) -> float:
        return math.log(self.sym.words.get(word, 1) / self.total)

    # -- the three passes; each returns (lines, marks) built on the previous one
    def _pass_unknown(self, lines, marks):
        o, out_lines, out_marks = self.o, [], []
        for li, line in enumerate(lines):
            toks, reps = list(_TOKEN.finditer(line)), []
            plain = [m.group() for m in toks]
            for ti, m in enumerate(toks):
                t = m.group()
                if not t[0].isalpha() or "'" in t or len(t) < o["min_len"] or t.lower() in self.sym.words:
                    continue
                if o["skip_names"] and t[0].isupper() and not self._sentence_start(plain, ti, lines, li):
                    continue
                lw = t.lower()
                names = [lw]
                eds = [0]
                spaces = [0]
                freq = [self._flog(lw)]
                for c, d in self.candidates(lw):
                    names.append(c); eds.append(d); spaces.append(0); freq.append(self._flog(c))
                if len(lw) >= o["split_min_len"]:
                    for s in self.splits(lw):
                        parts = s.split(" ")
                        names.append(s); eds.append(0); spaces.append(len(parts) - 1)
                        freq.append(sum(self._flog(p) for p in parts) / len(parts))
                if len(names) == 1:
                    continue
                left, right = self._context(plain, ti, lines, li)
                lm = self.lm_scores(left, names, right)
                score = [lm[i] - o["lam_edit"] * eds[i] - o["lam_split"] * spaces[i] + o["lam_freq"] * freq[i] for i in range(len(names))]
                best = max(range(1, len(names)), key=lambda i: score[i])
                if score[best] - score[0] > o["delta"]:
                    reps.append((m.start(), m.end(), self._case(t, names[best]), t))
            new_line, new_marks = apply_replacements(line, marks[li], reps)
            out_lines.append(new_line); out_marks.append(new_marks)
        return out_lines, out_marks

    def _free(self, marks_line, start, end):
        return not any(s < end and start < e for s, e, _ in marks_line)

    def _pass_rare(self, lines, marks):
        o, out_lines, out_marks = self.o, [], []
        for li, line in enumerate(lines):
            toks, reps = list(_TOKEN.finditer(line)), []
            plain = [m.group() for m in toks]
            for ti, m in enumerate(toks):
                t = m.group(); lw = t.lower()
                if not t[0].isalpha() or "'" in t or len(t) < 3 or lw not in self.sym.words or self.rank[lw] < o["rare_rank"]:
                    continue
                if not self._free(marks[li], m.start(), m.end()):
                    continue
                if t[0].isupper() and not self._sentence_start(plain, ti, lines, li):
                    continue
                cands = self.candidates(lw)
                if not cands:
                    continue
                names = [lw] + [c for c, _ in cands]
                eds = [0] + [d for _, d in cands]
                left, right = self._context(plain, ti, lines, li)
                lm = self.lm_scores(left, names, right)
                score = [lm[i] - o["rare_lam_edit"] * eds[i] + o["rare_lam_freq"] * self._flog(names[i]) for i in range(len(names))]
                best = max(range(1, len(names)), key=lambda i: score[i])
                if score[best] - score[0] > o["rare_delta"]:
                    reps.append((m.start(), m.end(), self._case(t, names[best]), t))
            new_line, new_marks = apply_replacements(line, marks[li], reps)
            out_lines.append(new_line); out_marks.append(new_marks)
        return out_lines, out_marks

    def _pass_common(self, lines, marks):
        """One masked pass per word: compare the word itself with one-edit alternatives that are single word pieces."""
        o = self.o
        single = lambda w: (lambda ids: ids[0] if len(ids) == 1 and ids[0] != self.tok.unk else None)(self.tok.word(w))
        items = []
        for li, line in enumerate(lines):
            toks = list(_TOKEN.finditer(line))
            plain = [m.group() for m in toks]
            for ti, m in enumerate(toks):
                t = m.group(); lw = t.lower()
                if not t[0].isalpha() or "'" in t or len(t) < 3 or lw not in self.sym.words:
                    continue
                if not self._free(marks[li], m.start(), m.end()):
                    continue
                if t[0].isupper() and not self._sentence_start(plain, ti, lines, li):
                    continue
                oid = single(lw)
                if oid is None:
                    continue
                cands = self.candidates(lw, max_distance=1, k=o["rw_k"], only=lambda w: single(w) is not None)
                cands = sorted(cands, key=lambda c: -self.sym.words[c[0]])
                if not cands:
                    continue
                left, right = self._context(plain, ti, lines, li)
                L = self.tok.encode(left)[-o["ctx"]:]; R = self.tok.encode(right)[: o["ctx"]]
                seq = [self.tok.cls] + L + [self.tok.mask] + R + [self.tok.sep]
                items.append(dict(li=li, m=m, t=t, lw=lw, oid=oid, seq=seq, pos=1 + len(L),
                                  cands=[(c, d, single(c)) for c, d in cands]))
        reps_by_line = {}
        for a in range(0, len(items), 16):
            batch = items[a:a + 16]
            logits = self._run([x["seq"] for x in batch])
            for i, x in enumerate(batch):
                lp = self._log_softmax(logits[i, x["pos"]])
                s0 = lp[x["oid"]] + o["rw_lam_freq"] * self._flog(x["lw"])
                best, bs = None, -1e18
                for c, d, cid in x["cands"]:
                    sc = lp[cid] - o["rw_lam_edit"] * d + o["rw_lam_freq"] * self._flog(c)
                    if sc > bs:
                        best, bs = c, sc
                if bs - s0 > o["rw_delta"]:
                    reps_by_line.setdefault(x["li"], []).append((x["m"].start(), x["m"].end(), self._case(x["t"], best), x["t"]))
        out_lines, out_marks = [], []
        for li, line in enumerate(lines):
            new_line, new_marks = apply_replacements(line, marks[li], sorted(reps_by_line.get(li, [])))
            out_lines.append(new_line); out_marks.append(new_marks)
        return out_lines, out_marks

    def fix_lines(self, lines: list[str], return_marks: bool = False):
        """Returns the fixed lines. With return_marks also, per line, (start, end, original word) for every changed word."""
        lines = [detok(l) for l in lines]
        marks = [[] for _ in lines]
        for stage in (self._pass_unknown, self._pass_rare, self._pass_common):
            lines, marks = stage(lines, marks)
        return (lines, marks) if return_marks else lines
