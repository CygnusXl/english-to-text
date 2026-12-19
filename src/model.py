"""CRNN: CNN feature extractor -> 2-layer BiLSTM -> per-timestep character logits (for CTC).

Input  [B, 1, 64, W]   (see src.preprocess.normalize_line)
Output [T, B, NUM_CLASSES] with T = W / 4, the layout nn.CTCLoss expects (after log_softmax).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.vocabulary import NUM_CLASSES


def _block(cin: int, cout: int, pool: tuple[int, int] | None) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(cin, cout, 3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    ]
    if pool is not None:
        layers.append(nn.MaxPool2d(pool))
    return nn.Sequential(*layers)


class CRNN(nn.Module):
    def __init__(self, num_classes: int = NUM_CLASSES, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.cnn = nn.Sequential(
            _block(1, 32, (2, 2)),     # height 64 -> 32, width / 2
            _block(32, 64, (2, 2)),    # 32 -> 16, width / 4
            _block(64, 128, None),
            _block(128, 128, (2, 1)),  # 16 -> 8
            _block(128, 256, None),
            _block(256, 256, (2, 1)),  # 8 -> 4
            _block(256, 256, (4, 1)),  # 4 -> 1
        )
        self.rnn = nn.LSTM(256, hidden, num_layers=2, bidirectional=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.cnn(x)                    # [B, C, 1, T]
        features = features.squeeze(2).permute(2, 0, 1)  # [T, B, C]
        out, _ = self.rnn(features)
        return self.fc(self.drop(out))            # [T, B, classes]
