"""Train the CRNN-CTC line recognizer on IAM lines plus messy SMHD lines.

Run from the repository root (see README for the full recipe):

    python -m src.smhd --out data/processed/smhd_lines
    python -m src.train --smhd data/processed/smhd_lines --smhd-repeat 1 --epochs 40

The best checkpoint (lowest validation CER on SMHD when it is used, otherwise on IAM) is saved
to checkpoints/best.pt. The log prints CER/WER for each validation set separately.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import ConcatDataset, DataLoader

from src.dataset import HFLineDataset, LocalLineDataset, collate, iam_eval_split, load_iam
from src.decode import greedy_decode, save_checkpoint
from src.metrics import corpus_cer, corpus_wer
from src.model import CRNN


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: str) -> tuple[float, float]:
    model.eval()
    refs: list[str] = []
    hyps: list[str] = []
    for x, _, _, texts in loader:
        hyps += greedy_decode(model(x.to(device)))
        refs += texts
    return corpus_cer(refs, hyps), corpus_wer(refs, hyps)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--smhd", help="folder made by `python -m src.smhd` (messy student lines)")
    p.add_argument("--smhd-repeat", type=int, default=1,
                   help="times the SMHD train lines are repeated per epoch (raises the messy share of the mix)")
    p.add_argument("--no-iam", action="store_true", help="train on SMHD only (smoke tests, ablations)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="checkpoints/best.pt")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    train_sets, val_sets = [], {}
    if not args.no_iam:
        raw = load_iam()
        train_sets.append(HFLineDataset(raw["train"], train=True))
        val_sets["IAM"] = HFLineDataset(raw[iam_eval_split(raw)], train=False)
    if args.smhd:
        train_sets += [LocalLineDataset(args.smhd, "train", train=True)] * args.smhd_repeat
        val_sets["SMHD"] = LocalLineDataset(args.smhd, "val", train=False)
    if not train_sets:
        raise SystemExit("Nothing to train on: pass --smhd, or drop --no-iam.")

    train_loader = DataLoader(ConcatDataset(train_sets), args.batch_size, shuffle=True,
                              collate_fn=collate, num_workers=args.workers, drop_last=True)
    val_loaders = {name: DataLoader(ds, args.batch_size, collate_fn=collate, num_workers=args.workers)
                   for name, ds in val_sets.items()}
    select_on = "SMHD" if "SMHD" in val_loaders else "IAM"
    print(f"device {device} | train lines {sum(len(s) for s in train_sets)} | "
          f"validation: {', '.join(f'{k} {len(v)}' for k, v in val_sets.items())} | checkpoint chosen on {select_on}")

    model = CRNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, args.lr, total_steps=args.epochs * len(train_loader))
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler(enabled=use_amp)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    best = float("inf")
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for x, labels, label_lengths, _ in train_loader:
            x = x.to(device)
            with torch.autocast(device_type=device, enabled=use_amp):
                logits = model(x)
            log_probs = logits.float().log_softmax(-1)
            input_lengths = torch.full((x.size(0),), log_probs.size(0), dtype=torch.long)
            loss = ctc(log_probs, labels, input_lengths, label_lengths)
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            total += loss.item()

        report, chosen, scores = [], None, {}
        for name, loader in val_loaders.items():
            c, w = evaluate(model, loader, device)
            scores[name] = {"cer": c, "wer": w}
            report.append(f"{name} CER {c:.2%} WER {w:.2%}")
            if name == select_on:
                chosen = c
        print(f"epoch {epoch:3d} | loss {total / len(train_loader):.3f} | " + " | ".join(report), flush=True)
        if chosen < best:
            best = chosen
            save_checkpoint(args.out, model, epoch=epoch, val=scores)
    print(f"best {select_on} validation CER {best:.2%} -> {args.out}")


if __name__ == "__main__":
    main()
