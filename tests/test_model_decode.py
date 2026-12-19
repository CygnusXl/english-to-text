"""Tests for the model, CTC decoding and the inference entry point used by the app."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from src.decode import greedy_decode, load_for_inference, save_checkpoint  # noqa: E402
from src.model import CRNN  # noqa: E402
from src.preprocess import IMG_H, IMG_W, normalize_line  # noqa: E402
from src.vocabulary import NUM_CLASSES, encode  # noqa: E402


def test_forward_shape_and_ctc_loss_is_finite():
    model = CRNN().eval()
    x = torch.from_numpy(normalize_line(np.full((50, 400), 255, np.uint8)))[None, None]
    logits = model(x)
    assert logits.shape == (IMG_W // 4, 1, NUM_CLASSES)
    labels = torch.tensor(encode("hi there"))
    loss = torch.nn.CTCLoss(zero_infinity=True)(
        logits.log_softmax(-1), labels, torch.tensor([logits.size(0)]), torch.tensor([len(labels)])
    )
    assert torch.isfinite(loss)


def test_greedy_decode_merges_repeats_and_drops_blanks():
    a, b = encode("a")[0], encode("b")[0]
    steps = [0, a, a, 0, a, b, b, 0]  # blank a a blank a b b blank -> "aab"
    logits = torch.zeros(len(steps), 1, NUM_CLASSES)
    for t, c in enumerate(steps):
        logits[t, 0, c] = 10.0
    assert greedy_decode(logits) == ["aab"]


def test_load_for_inference_contract(tmp_path):
    path = str(tmp_path / "ckpt.pt")
    save_checkpoint(path, CRNN(), epoch=0)
    recognize = load_for_inference(path, "cpu")
    crops = [np.full((80, 500), 255, np.uint8), np.full((60, 900), 200, np.uint8)]
    out = recognize(crops)
    assert isinstance(out, list) and len(out) == 2 and all(isinstance(t, str) for t in out)
    assert recognize([]) == []


def test_checkpoint_with_other_charset_is_rejected(tmp_path):
    path = str(tmp_path / "bad.pt")
    torch.save({"model": CRNN().state_dict(), "charset": "abc"}, path)
    with pytest.raises(ValueError):
        load_for_inference(path, "cpu")
