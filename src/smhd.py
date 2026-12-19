"""Prepare the Student Messy Handwritten Dataset (SMHD) for line-level training.

The Hugging Face copy (marfberg/Student-Messy-Handwritten-Dataset) has one page scan and one
transcription per page, and every transcript line matches one handwritten line. We use that
known line count to cut each page into lines. Pages where that many clear lines cannot be
found are skipped and counted, never guessed.

In the transcripts '#' marks a crossed-out word that was not transcribed. By default the '#'
is removed, so the model learns to skip struck-out words. `--crossouts skip-lines` drops every
line that contains one instead.

Run from the repository root:

    python -m src.smhd --out data/processed/smhd_lines                # downloads from Hugging Face
    python -m src.smhd --src /path/to/local/copy --out data/processed/smhd_lines

Output: <out>/images/*.png and <out>/labels.tsv with columns  split <TAB> path <TAB> text.
Data license: CC BY-NC 4.0 (non-commercial). Source: Nisa, Thom, Ciesielski, Tennakoon (2023),
RMIT University, DOI 10.25439/rmt.24312715.v1.
"""

from __future__ import annotations

import argparse
import re
import zlib
from pathlib import Path

import cv2
import numpy as np

from src.line_detection import flatten_lighting, threshold_ink
from src.vocabulary import CHARS

REPO_ID = "marfberg/Student-Messy-Handwritten-Dataset"


def split_of(page_id: str) -> str:
    """Deterministic train/val/test split by PAGE, so lines of one page never leak across splits."""
    bucket = zlib.crc32(page_id.encode()) % 100
    return "train" if bucket < 80 else "val" if bucket < 90 else "test"


def clean_label(text: str, crossouts: str = "strip") -> str | None:
    """Prepare one transcript line. Returns None when the line should be dropped."""
    if "#" in text:
        if crossouts == "skip-lines":
            return None
        text = text.replace("#", " ")
    text = re.sub(r"\s+", " ", text).strip()
    text = "".join(c for c in text if c in CHARS)
    return text or None


def segment_n_lines(gray: np.ndarray, n: int, pad_fraction: float = 0.15) -> list[tuple[int, int]] | None:
    """Cut a page into exactly `n` lines when the line count is known.

    Finds n peaks in the smoothed row-wise ink profile and cuts at the valleys between them.
    Returns n (y0, y1) row ranges in full-resolution coordinates, or None if n clear lines
    could not be found.
    """
    from scipy.ndimage import gaussian_filter1d
    from scipy.signal import find_peaks

    if n < 1:
        return None
    height, width = gray.shape
    scale = 800.0 / width
    small = cv2.resize(gray, (800, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    _, flat = flatten_lighting(small)
    ink = threshold_ink(flat)

    margin = int(0.04 * ink.shape[1])  # ignore scanner borders
    profile = (ink[:, margin:ink.shape[1] - margin] > 0).sum(axis=1).astype(np.float32)
    rows = np.where(profile > 0.01 * profile.max())[0] if profile.max() > 0 else np.array([])
    if len(rows) < n:
        return None
    top, bottom = int(rows[0]), int(rows[-1])
    spacing = (bottom - top) / n
    smooth = gaussian_filter1d(profile, sigma=max(1.0, spacing / 8))
    peaks, props = find_peaks(smooth, distance=max(1, int(spacing * 0.6)), prominence=0)
    if len(peaks) < n:
        return None
    keep = np.sort(peaks[np.argsort(props["prominences"])[-n:]])

    cuts = [top]
    for a, b in zip(keep[:-1], keep[1:]):
        cuts.append(int(a + np.argmin(smooth[a:b + 1])))
    cuts.append(bottom + 1)

    pad = int(spacing * pad_fraction)
    return [
        (max(0, int((y0 - pad) / scale)), min(height, int((y1 + pad) / scale)))
        for y0, y1 in zip(cuts[:-1], cuts[1:])
    ]


def trim_columns(crop: np.ndarray, pad: int = 20) -> np.ndarray:
    """Remove empty paper left and right of the writing."""
    if crop.size == 0:
        return crop
    dark = (crop < 0.65 * float(np.median(crop))).sum(axis=0)
    xs = np.where(dark >= 3)[0]
    if len(xs) == 0:
        return crop
    return crop[:, max(0, xs[0] - pad): xs[-1] + pad]


def prepare(src: Path, out: Path, crossouts: str = "strip", max_pages: int = 0) -> dict:
    """Cut every page under src/scans into line images and write labels.tsv. Returns counts."""
    (out / "images").mkdir(parents=True, exist_ok=True)
    pages = sorted((src / "scans").glob("*.jpg"))
    if max_pages:
        pages = pages[:max_pages]

    rows: list[tuple[str, str, str]] = []
    used = skipped = 0
    for scan in pages:
        transcript = src / "transcriptions" / f"{scan.stem}.txt"
        if not transcript.exists():
            continue
        lines = [l for l in transcript.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        gray = cv2.imread(str(scan), cv2.IMREAD_GRAYSCALE)
        bounds = segment_n_lines(gray, len(lines)) if gray is not None and lines else None
        if bounds is None:
            skipped += 1
            continue
        used += 1
        split = split_of(scan.stem)
        for i, ((y0, y1), raw) in enumerate(zip(bounds, lines)):
            label = clean_label(raw, crossouts)
            if label is None:
                continue
            name = f"{scan.stem}_{i:02d}.png"
            cv2.imwrite(str(out / "images" / name), trim_columns(gray[y0:y1]))
            rows.append((split, f"images/{name}", label))

    with open(out / "labels.tsv", "w", encoding="utf-8") as f:
        for row in rows:
            f.write("\t".join(row) + "\n")
    lines_per_split = {s: sum(1 for r in rows if r[0] == s) for s in ("train", "val", "test")}
    return {"pages_used": used, "pages_skipped": skipped, "lines": lines_per_split}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", help="local copy of the repo (scans/, transcriptions/); downloads if omitted")
    parser.add_argument("--out", default="data/processed/smhd_lines")
    parser.add_argument("--crossouts", choices=["strip", "skip-lines"], default="strip")
    parser.add_argument("--max-pages", type=int, default=0, help="0 = all pages")
    args = parser.parse_args()

    if args.src:
        src = Path(args.src)
    else:
        from huggingface_hub import snapshot_download

        src = Path(snapshot_download(REPO_ID, repo_type="dataset"))

    result = prepare(src, Path(args.out), args.crossouts, args.max_pages)
    print(f"pages used {result['pages_used']}, skipped {result['pages_skipped']} "
          f"(line count not found); lines {result['lines']}")


if __name__ == "__main__":
    main()
