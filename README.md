# english-to-text

English handwriting-to-text with a custom CRNN-CTC model (PyTorch).
University Deep Learning project: a full-page photo or scan of English
handwritten notes goes in, editable text comes out.

> **Status: recognizer, training, evaluation code and the GitHub Pages website are in place; no model has been trained yet.**
> No accuracy numbers exist, and none will be claimed until they are measured.

## Goal

1. Preprocess a page image (OpenCV).
2. Detect and crop text lines.
3. Recognize each line with a CNN + BiLSTM + CTC model trained from scratch.
4. Optionally fix near-miss words with an offline dictionary step (NLP).
5. Join the lines in reading order and return text.

## Limitations (to be extended as we learn more)

- English only, conventional left-to-right, top-to-bottom notes.
- Training data is IAM (neat handwriting, many writers) plus SMHD (messy student
  scans with cross-outs). Neither contains phone photos, so results on your own
  notes must be measured separately (see "Honest evaluation" below).
- SMHD is licensed CC BY-NC 4.0 (non-commercial use only).
- The NLP correction step can also change names and rare words by mistake.
- Not every handwriting style is supported.

## Project structure

```
data/            raw, processed, real_page_test (kept out of Git)
notebooks/       dataset analysis
scripts/         helper scripts (check_env.py, make_demo_pages.py)
src/             line_detection (page cleanup + line finding), preprocess, vocabulary,
                 model, augment, dataset, smhd (data preparation), train, decode,
                 correct (NLP step), evaluate, metrics, recognizer (app bridge)
tests/           unit tests
checkpoints/     model weights (kept out of Git)
results/         curves, tables, example predictions
```

## Training

Install the training packages (install `torch` first so it matches your CUDA build):

```bash
pip install -r requirements-train.txt
```

1. **Prepare the messy data (SMHD).** Downloads the Hugging Face copy and cuts each page
   into lines using the known line count. Pages where that many lines cannot be found are
   skipped and reported.

   ```bash
   python -m src.smhd --out data/processed/smhd_lines
   ```

   In the transcripts `#` marks a crossed-out word that was not transcribed. By default the
   `#` is removed so the model learns to skip struck-out words; `--crossouts skip-lines`
   drops those lines instead. Try both and compare.

2. **Train on IAM + SMHD.** IAM (`Teklia/IAM-line`) downloads automatically.

   ```bash
   python -m src.train --smhd data/processed/smhd_lines --smhd-repeat 1 --epochs 40
   ```

   `--smhd-repeat` repeats the SMHD lines in each epoch, which raises the messy share of the
   mix. Try 1 and 2 and keep the one with the lower SMHD validation CER. The checkpoint with
   the best SMHD validation CER is saved to `checkpoints/best.pt`.

3. **Evaluate**, with and without the NLP step:

   ```bash
   python -m src.evaluate --checkpoint checkpoints/best.pt --smhd data/processed/smhd_lines --iam
   ```

### Honest evaluation

Validation and test lines are split **by page**, so no page contributes to both training and
testing. For the number that matters, photograph 30-50 lines of your own handwriting, save
each as `<name>.png` with the exact text in `<name>.txt` inside `data/real_page_test/`, keep
them out of training, and run:

```bash
python -m src.evaluate --checkpoint checkpoints/best.pt --own data/real_page_test
```

Report corpus CER and WER (total edits divided by total reference characters or words), and
report the "model only" and "model + NLP fix" rows side by side.

## Website (GitHub Pages)

`site/` is a static website that does everything in the visitor's browser (no server, no API, the photo
is never uploaded): OpenCV.js cleans and straightens the page, finds the text lines, the trained model
runs through ONNX Runtime Web, and an optional dictionary step fixes near-miss words. The JavaScript
mirrors `src/line_detection.py`, `src/preprocess.py` and `src/correct.py`.

**Publish it**

1. Train, then export the model for the browser (see `site/model/README.md`):

   ```bash
   python -m scripts.export_onnx --checkpoint checkpoints/best.pt --out site/model
   git add site/model/model.onnx site/model/model.json
   ```

2. Merge into `main` and push. On GitHub: **Settings > Pages > Build and deployment > Source: GitHub Actions**.
   `.github/workflows/pages.yml` then publishes `site/` at `https://<user>.github.io/english-to-text/`.
   (Without a model the site still works as a line-detection demo and says that no model is installed.)

**Try it locally**: `python3 -m http.server 8000 --directory site`, then open <http://localhost:8000>.
The page also has a picker with three sample pages from the SMHD test split (`site/samples/`, CC BY-NC 4.0),
so you can try it without your own photo. The model never trained on those pages.

**Tests**: `node --test tests/js/site.test.mjs` (no packages needed).

### What has been measured (line detection)

Pages in SMHD have known line counts, which makes automatic line detection measurable:

| Detector | Pages | Exact line count | Within 1 line | Off by more than 2 |
|---|---|---|---|---|
| old projection profile (`detect_lines`) | 60 | 26 | 41 | 11 |
| `detect_lines_adaptive`, first 60 pages | 60 | 54 | 60 | 0 |
| `detect_lines_adaptive`, 60 other pages (not used to choose settings) | 60 | 52 | 59 | 1 |

The browser code gives identical boxes to the Python code on the same masks (60 of 60 pages). These
numbers are about *finding lines*, not about reading them: no model has been trained yet.

## Milestone 1: inspect your environment

```bash
python3 scripts/check_env.py
```

The script only reads information; it installs nothing.

## Web app (Streamlit)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The app is a step-by-step walkthrough: original image, grayscale, lighting
flattening, ink mask, straightening, line detection (with the projection
profile), line crops, and recognition. Each step shows the image and an
explanation below it, using the real numbers from the page being processed.

Current state: steps 1-7 work. Step 8 (text) is disabled until a trained
checkpoint exists at `checkpoints/best.pt`; the app shows a notice instead of
inventing text. Once a checkpoint is there, the sidebar has an "NLP word
correction" switch (off by default). No external API is used.

### Examples

`examples/manifest.csv` (columns `file, title, ground_truth, source`) lists
the pages offered in the **Example page** selector. The three demo pages that
ship with the repo are drawn by `scripts/make_demo_pages.py` with a computer
font. They are **not** real handwriting and **not** from the training data.
Real test-set samples will be exported into the same folder and manifest
after the dataset has been inspected (Milestone 2), and the app will then
show the model output next to the ground truth with CER and WER.

Run the tests with `pip install pytest` then `python3 -m pytest tests -v`.
The line-detection tests use a synthetic page, so they check the geometry
code, not real handwriting accuracy.

### Deploy on Streamlit Community Cloud

1. Push this repo to GitHub.
2. In Streamlit Community Cloud choose **New app**, pick this repo, branch
   `main`, and main file path `app.py`.
3. Once a model is trained, the weights must be in the repo for the deployed
   app to see them. `checkpoints/*.pt` is git-ignored, so add the final model
   on purpose: `git add -f checkpoints/best.pt` (keep it under GitHub's
   100 MB file limit, or use Git LFS). Also add `torch` to `requirements.txt`
   at that point, and `symspellpy` if you want the NLP correction switch to work.

## Dataset attribution

- **IAM Handwriting Database**, line-level copy `Teklia/IAM-line` (MIT license):
  https://huggingface.co/datasets/Teklia/IAM-line
- **Student Messy Handwritten Dataset (SMHD)**, CC BY-NC 4.0 (non-commercial). Nisa, H.,
  Thom, J., Ciesielski, V., Tennakoon, R. (2023). RMIT University.
  DOI 10.25439/rmt.24312715.v1. Hugging Face copy:
  https://huggingface.co/datasets/marfberg/Student-Messy-Handwritten-Dataset

## AI assistance

This project was developed with help from an AI assistant (Claude). A
detailed log will be kept in `docs/ai_usage_log.md` to match university
requirements.
