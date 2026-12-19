"""Export a trained checkpoint to ONNX so the GitHub Pages site can run it in the browser.

    python -m scripts.export_onnx --checkpoint checkpoints/best.pt --out site/model

Writes  <out>/model.onnx  (full precision, about 29 MB)  and  <out>/model.json  (character set
and input size, which the website reads so it always matches the model it loaded).

The exported graph takes  image [batch, 1, 64, 1024]  (ink = high, see src/preprocess.py)
and returns  logits [256, batch, num_classes]  (class 0 is the CTC blank).
The script then runs the ONNX model next to the PyTorch one and stops if they disagree.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.decode import load_model
from src.preprocess import IMG_H, IMG_W
from src.vocabulary import CHARS, NUM_CLASSES


def export(checkpoint: str, out_dir: str, opset: int = 17, tolerance: float = 1e-3) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model = load_model(checkpoint, "cpu").eval()
    dummy = torch.zeros(2, 1, IMG_H, IMG_W)

    kwargs = dict(
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch"}, "logits": {1: "batch"}},
        opset_version=opset,
    )
    path = out / "model.onnx"
    try:  # newer PyTorch: ask for the classic exporter, which handles LSTM with a dynamic batch
        torch.onnx.export(model, dummy, str(path), dynamo=False, **kwargs)
    except TypeError:
        torch.onnx.export(model, dummy, str(path), **kwargs)

    (out / "model.json").write_text(
        json.dumps(
            {
                "charset": CHARS,
                "num_classes": NUM_CLASSES,
                "blank": 0,
                "img_h": IMG_H,
                "img_w": IMG_W,
                "timesteps": IMG_W // 4,
            },
            indent=2,
        )
    )

    # Safety check: the ONNX model must give the same logits as the PyTorch model.
    import onnxruntime as ort

    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    x = rng.random((3, 1, IMG_H, IMG_W), dtype=np.float32)
    with torch.no_grad():
        expected = model(torch.from_numpy(x)).numpy()
    got = session.run(None, {"image": x})[0]
    worst = float(np.abs(expected - got).max())
    print(f"max |PyTorch - ONNX| logit difference: {worst:.2e}")
    if worst > tolerance:
        raise SystemExit(f"ONNX output differs from PyTorch by {worst:.3g} (> {tolerance}); do not deploy this file")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.1f} MB) and {out / 'model.json'}")
    return path


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", default="checkpoints/best.pt")
    p.add_argument("--out", default="site/model")
    p.add_argument("--opset", type=int, default=17)
    args = p.parse_args()
    export(args.checkpoint, args.out, args.opset)
