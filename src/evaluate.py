"""Measure a trained checkpoint on held-out lines, with and without the NLP correction step.

    python -m src.evaluate --checkpoint checkpoints/best.pt --smhd data/processed/smhd_lines
    python -m src.evaluate --checkpoint checkpoints/best.pt --iam
    python -m src.evaluate --checkpoint checkpoints/best.pt --own data/real_page_test

--own is a folder of your own line crops: <name>.png (or .jpg) next to <name>.txt holding the
exact transcription. Those lines must never be used for training; they are the honest test.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path

import torch

from src.dataset import iter_folder, iter_iam, iter_smhd
from src.decode import load_for_inference
from src.metrics import corpus_cer, corpus_wer


def score(recognizers: dict, samples: list) -> dict:
    """samples: list of (gray, reference). Returns {variant: (cer, wer)}."""
    crops = [g for g, _ in samples]
    refs = [r for _, r in samples]
    out = {}
    for name, recognizer in recognizers.items():
        hyps = recognizer(crops)
        out[name] = (corpus_cer(refs, hyps), corpus_wer(refs, hyps))
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--smhd", help="folder made by `python -m src.smhd` (uses its test split)")
    p.add_argument("--iam", action="store_true", help="evaluate on the IAM test split")
    p.add_argument("--own", help="folder of your own line crops with .txt transcriptions")
    p.add_argument("--limit", type=int, default=0, help="max lines per set (0 = all)")
    p.add_argument("--csv", help="also write the table to this CSV file")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    recognizers = {"model only": load_for_inference(args.checkpoint, device, correct=False)}
    if importlib.util.find_spec("symspellpy") is not None:
        recognizers["model + NLP fix"] = load_for_inference(args.checkpoint, device, correct=True)
    else:
        print("symspellpy is not installed: skipping the NLP-fix comparison (pip install symspellpy).")

    sets = {}
    if args.smhd:
        sets["SMHD test"] = list(iter_smhd(args.smhd, "test", args.limit))
    if args.iam:
        sets["IAM test"] = list(iter_iam("test", args.limit))
    if args.own:
        sets["own notes"] = list(iter_folder(args.own, args.limit))
    if not sets:
        raise SystemExit("Choose at least one of --smhd, --iam, --own.")

    rows = []
    for set_name, samples in sets.items():
        if not samples:
            print(f"{set_name}: no samples found")
            continue
        for variant, (c, w) in score(recognizers, samples).items():
            rows.append((set_name, len(samples), variant, c, w))
            print(f"{set_name:10s} n={len(samples):5d}  {variant:16s} CER {c:.2%}  WER {w:.2%}")

    if args.csv:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["set", "lines", "variant", "cer", "wer"])
            writer.writerows(rows)


if __name__ == "__main__":
    main()
