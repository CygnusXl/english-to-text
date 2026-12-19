# Model files for the website

The site needs two files in this folder. Until both exist it still cleans the page and finds
the text lines, but it cannot read them (it says so; it never invents text).

- `model.onnx`  the trained recognizer (about 17.5 MB)
- `model.json`  character set and input size (written together with `model.onnx`)

Create them from a trained checkpoint, from the repository root:

```bash
pip install onnx onnxruntime            # one-time, only needed for the export
python -m scripts.export_onnx --checkpoint checkpoints/best.pt --out site/model
git add site/model/model.onnx site/model/model.json
```

The export script runs the ONNX model next to the PyTorch model on random input and stops if
their outputs differ, so a bad export cannot be deployed by accident.

Do not commit a model from a smoke-test or short run: the site would then show confident-looking
nonsense. Commit the checkpoint you evaluated (see the README, "Honest evaluation").
