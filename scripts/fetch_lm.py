"""Download the language model for the website's optional "surrounding sentence" step into site/lm/.

    python -m scripts.fetch_lm

The file is DistilBERT (Apache-2.0) in 8-bit ONNX form from the Hugging Face repository Xenova/distilbert-base-uncased.
The download is checked against a known SHA-256 so a damaged or changed file is rejected.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

URL = "https://huggingface.co/Xenova/distilbert-base-uncased/resolve/main/onnx/model_quantized.onnx"
SHA256 = "52ff4db0aaa896d9af790a1464373a77923dcd27d0479859f429598c888d8b09"
TARGET = Path(__file__).resolve().parents[1] / "site" / "lm" / "distilbert-mlm-quantized.onnx"


def main() -> None:
    if TARGET.exists() and hashlib.sha256(TARGET.read_bytes()).hexdigest() == SHA256:
        print("Already downloaded and verified:", TARGET)
        return
    print("Downloading about 66 MB ...")
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    tmp = TARGET.with_suffix(".part")
    with urllib.request.urlopen(URL) as response, open(tmp, "wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != SHA256:
        tmp.unlink()
        sys.exit("The downloaded file does not match the expected checksum; it was deleted.")
    tmp.replace(TARGET)
    print("Saved and verified:", TARGET)


if __name__ == "__main__":
    main()
