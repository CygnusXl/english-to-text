"""Datasets for training and evaluation.

IAM lines (Hugging Face `Teklia/IAM-line`, columns `image` and `text`, MIT license) are neat
handwriting from many writers. SMHD lines (made by `python -m src.smhd`) are messy student
writing with cross-outs. Training mixes both.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from src.augment import augment
from src.preprocess import normalize_line
from src.vocabulary import encode

IAM_REPO = "Teklia/IAM-line"


class HFLineDataset(Dataset):
    """A Hugging Face split with `image` (PIL) and `text` columns, such as IAM lines."""

    def __init__(self, hf_split, train: bool):
        self.ds, self.train = hf_split, train

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        row = self.ds[i]
        gray = np.array(row["image"].convert("L"))
        if self.train:
            gray = augment(gray)
        return torch.from_numpy(normalize_line(gray))[None], torch.tensor(encode(row["text"]), dtype=torch.long), row["text"]


class LocalLineDataset(Dataset):
    """Line images and labels.tsv written by `python -m src.smhd`."""

    def __init__(self, root: str | Path, split: str, train: bool):
        self.root, self.train = Path(root), train
        self.rows: list[tuple[str, str]] = []
        with open(self.root / "labels.tsv", encoding="utf-8") as f:
            for line in f:
                s, path, text = line.rstrip("\n").split("\t")
                if s == split:
                    self.rows.append((path, text))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        path, text = self.rows[i]
        gray = cv2.imread(str(self.root / path), cv2.IMREAD_GRAYSCALE)
        if self.train:
            gray = augment(gray)
        return torch.from_numpy(normalize_line(gray))[None], torch.tensor(encode(text), dtype=torch.long), text


def collate(batch):
    """-> images [B,1,H,W], concatenated labels, label lengths, texts."""
    xs, ys, texts = zip(*batch)
    return (
        torch.stack(xs),
        torch.cat(ys),
        torch.tensor([len(y) for y in ys], dtype=torch.long),
        list(texts),
    )


def load_iam():
    """Download (first time) and return the IAM line dataset dict."""
    from datasets import load_dataset

    return load_dataset(IAM_REPO)


def iam_eval_split(raw) -> str:
    return "validation" if "validation" in raw else "test"


# ----------------------------------------------------------------------------
# Raw (gray image, text) iterators for evaluation
# ----------------------------------------------------------------------------
def iter_iam(split: str = "test", limit: int = 0) -> Iterator[tuple[np.ndarray, str]]:
    ds = load_iam()[split]
    for i, row in enumerate(ds):
        if limit and i >= limit:
            break
        yield np.array(row["image"].convert("L")), row["text"]


def iter_smhd(root: str | Path, split: str = "test", limit: int = 0) -> Iterator[tuple[np.ndarray, str]]:
    data = LocalLineDataset(root, split, train=False)
    for i, (path, text) in enumerate(data.rows):
        if limit and i >= limit:
            break
        yield cv2.imread(str(data.root / path), cv2.IMREAD_GRAYSCALE), text


def iter_folder(folder: str | Path, limit: int = 0) -> Iterator[tuple[np.ndarray, str]]:
    """Your own lines: <name>.png|jpg next to <name>.txt holding the true transcription."""
    count = 0
    for image_path in sorted(Path(folder).glob("*")):
        if image_path.suffix.lower() not in {".png", ".jpg", ".jpeg"}:
            continue
        txt = image_path.with_suffix(".txt")
        if not txt.exists():
            continue
        if limit and count >= limit:
            break
        count += 1
        yield cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE), txt.read_text(encoding="utf-8").strip()
