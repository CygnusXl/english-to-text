"""Measure the language-model word fixer on held-out lines, using the exported ONNX recognizer.

    python -m scripts.evaluate_context --iam --smhd data/processed/smhd_lines --split test

Prints character and word error rates for: the raw model output, the plain dictionary fix, and the
context fix. All three are compared after normalising the spacing around punctuation on both sides,
because the datasets' transcripts put spaces before punctuation. Use --split validation to tune,
and look at the test split only once.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort

from src.context_fix import ROOT, ContextFixer, detok
from src.dataset import iter_iam, iter_smhd
from src.metrics import corpus_cer, corpus_wer
from src.preprocess import normalize_line


def recognize(grays, model_dir: Path) -> tuple[list[str], str]:
    meta = json.loads((model_dir / "model.json").read_text())
    charset = meta["charset"]
    session = ort.InferenceSession(str(model_dir / "model.onnx"), providers=["CPUExecutionProvider"])
    name = session.get_inputs()[0].name
    out = []
    for i in range(0, len(grays), 16):
        x = np.stack([normalize_line(g) for g in grays[i:i + 16]])[:, None]
        best = session.run(None, {name: x})[0].argmax(-1).T
        for seq in best:
            prev, chars = 0, []
            for k in seq.tolist():
                if k != prev and k != 0:
                    chars.append(charset[k - 1])
                prev = k
            out.append("".join(chars))
    return out, charset


def dictionary_fix(fixer: ContextFixer, line: str) -> str:
    """What the website's plain dictionary option does: closest, most frequent word for every unknown word."""
    from symspellpy import Verbosity

    def one(t: str) -> str:
        if not t[0].isalpha() or len(t) < 4 or t.lower() in fixer.sym.words:
            return t
        hits = fixer.sym.lookup(t.lower(), Verbosity.CLOSEST, max_edit_distance=2)
        if not hits:
            return t
        return hits[0].term.capitalize() if t[0].isupper() else hits[0].term

    return "".join(one(t) for t in re.findall(r"[A-Za-z']+|[^A-Za-z']+", line))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-dir", default=str(ROOT / "site" / "model"))
    p.add_argument("--smhd", help="folder made by `python -m src.smhd`")
    p.add_argument("--iam", action="store_true")
    p.add_argument("--split", default="validation", choices=["validation", "test"])
    p.add_argument("--limit", type=int, default=0, help="max lines per set (0 = all)")
    args = p.parse_args()
    if not (args.smhd or args.iam):
        sys.exit("choose --iam and/or --smhd FOLDER")

    smhd_split = "val" if args.split == "validation" else "test"
    sets = {}
    if args.iam:
        sets["IAM " + args.split] = list(iter_iam(args.split, args.limit))
    if args.smhd:
        sets["SMHD " + args.split] = list(iter_smhd(args.smhd, smhd_split, args.limit))
    fixer = ContextFixer()
    for name, samples in sets.items():
        preds, charset = recognize([g for g, _ in samples], Path(args.model_dir))
        refs = [detok("".join(c for c in r if c in charset)) for _, r in samples]
        raw = [detok(x) for x in preds]
        rows = {
            "model only": raw,
            "dictionary fix": [dictionary_fix(fixer, x) for x in raw],
            "context fix": fixer.fix_lines(preds),
        }
        print(f"\n{name}: {len(samples)} lines")
        for label, hyps in rows.items():
            print(f"  {label:<16} CER {100 * corpus_cer(refs, hyps):5.2f}%   WER {100 * corpus_wer(refs, hyps):5.2f}%")


if __name__ == "__main__":
    main()
