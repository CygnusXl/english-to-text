# english-to-text

English handwriting-to-text with a custom CRNN-CTC model (PyTorch).
University Deep Learning project: a full-page photo or scan of English
handwritten notes goes in, editable text comes out.

> **Status: one model trained (IAM + SMHD). On held-out test lines it reaches 6.45% CER on IAM and 7.58% CER on SMHD
> (see "Results"). Nothing has been measured on phone photos or full pages yet.**

## Goal

1. Preprocess a page image (OpenCV).
2. Detect and crop text lines.
3. Recognize each line with a CNN + BiLSTM + CTC model trained from scratch.
4. Fix near-miss words with a small language model that reads the surrounding sentence, tidy punctuation and
   capital letters (NLP), and show the result next to the untouched text.
5. Join the lines in reading order and return text.

## Limitations (to be extended as we learn more)

- English only, conventional left-to-right, top-to-bottom notes.
- Training data is IAM (neat handwriting, many writers) plus SMHD (messy student
  scans with cross-outs). Neither contains phone photos, so results on your own
  notes must be measured separately (see "Honest evaluation" below).
- SMHD is licensed CC BY-NC 4.0 (non-commercial use only).
- The plain dictionary step (used only as a fallback on the site) can also change names and rare words by mistake. The language-model step only fixes
  words the dictionary does not know and cannot catch a wrong word that is itself a real word.
- Not every handwriting style is supported.

## Project structure

```
data/            raw, processed, real_page_test (kept out of Git)
site/            the GitHub Pages website (runs in the browser)
scripts/         helper scripts (check_env.py, make_demo_pages.py, export_onnx.py, evaluate_context.py)
src/             line_detection (page cleanup + line finding), preprocess, vocabulary,
                 model, augment, dataset, smhd (data preparation), train, decode,
                 correct + context_fix (NLP steps), evaluate, metrics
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

## Results

One training run (40 epochs, `python -m src.train --smhd data/processed/smhd_lines --epochs 40`), checkpoint chosen
by SMHD validation CER (best at epoch 35). The test splits were scored once, afterwards, with
`python -m src.evaluate --checkpoint checkpoints/run1.pt --iam --smhd data/processed/smhd_lines`:

| Test set | Lines | Model only (CER / WER) | Model + dictionary fix (CER / WER) |
|---|---|---|---|
| IAM | 2,915 | 6.45% / 21.80% | 6.07% / 17.10% |
| SMHD | 661 | 7.58% / 23.14% | 6.94% / 18.46% |

### Language-model fix (applied automatically on the website, shown next to the untouched text)

Measured with `python -m scripts.evaluate_context` on the same exported model, settings chosen on validation lines
and the test lines scored once (CER / WER; method and caveats in [`docs/grammar_fix.md`](docs/grammar_fix.md)):

| Test set | Lines | Model only | Plain dictionary fix | Language-model fix |
|---|---|---|---|---|
| IAM | 2,915 | 6.39% / 23.37% | 5.93% / 18.01% | **5.16% / 15.88%** |
| SMHD (pages 1 to 120 only) | 201 | 4.82% / 19.12% | 4.15% / 15.56% | **3.72% / 13.93%** |

These use spacing-normalised text on both sides, so they differ a little from the table above. The SMHD subset is
smaller and easier than the full 661-line split: compare rows within a table only.

What these numbers do **not** cover: the lines were cut using their transcripts, so a full page also suffers
line-finding errors (the detector gets the exact line count on about 87% of unseen SMHD pages); neither dataset
contains phone photos; there was no tuning and only one run.

## Website (GitHub Pages)

`site/` is a static website that does everything in the visitor's browser (no server, no API, the photo
is never uploaded): OpenCV.js cleans and straightens the page, finds the text lines, the trained model
runs through ONNX Runtime Web, and optional steps fix near-miss words (a dictionary, or DistilBERT reading the
surrounding sentence, downloaded once when the first page is read; it also splits merged words and fixes real words
that do not fit) and tidy punctuation and capitals. The
result page shows the untouched text on the left and the fixed text on the right, with changed words highlighted. The JavaScript
mirrors `src/line_detection.py`, `src/preprocess.py`, `src/correct.py` and `src/context_fix.py`.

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

**Tests**: `node --test tests/js/site.test.mjs tests/js/context.test.mjs` (no packages needed).

`site/lm/` holds the 66 MB language model (DistilBERT, Apache-2.0, see `site/lm/README.md`). It is kept in the
repository so the site needs no outside service. Cloudflare Pages rejects files over 25 MiB; GitHub Pages and
Netlify accept it.

### What has been measured (line detection)

Pages in SMHD have known line counts, which makes automatic line detection measurable:

| Detector | Pages | Exact line count | Within 1 line | Off by more than 2 |
|---|---|---|---|---|
| old projection profile (`detect_lines`) | 60 | 26 | 41 | 11 |
| `detect_lines_adaptive`, first 60 pages | 60 | 54 | 60 | 0 |
| `detect_lines_adaptive`, 60 other pages (not used to choose settings) | 60 | 52 | 59 | 1 |

The browser code gives identical boxes to the Python code on the same masks (60 of 60 pages). These
numbers are about *finding lines*, not about reading them; reading accuracy is in "Results".

## Milestone 1: inspect your environment

```bash
python3 scripts/check_env.py
```

The script only reads information; it installs nothing.

## Demo pages

`examples/manifest.csv` (columns `file, title, ground_truth, source`) lists
the demo pages. The three that ship with the repo are drawn by `scripts/make_demo_pages.py` with a computer
font. They are **not** real handwriting and **not** from the training data.
Real test-split pages are in `site/samples/`.

Run the tests with `pip install pytest` then `python3 -m pytest tests -v`.
The line-detection tests use a synthetic page, so they check the geometry
code, not real handwriting accuracy.

## Dataset attribution

- **IAM Handwriting Database**, line-level copy `Teklia/IAM-line` (MIT license):
  https://huggingface.co/datasets/Teklia/IAM-line
- **DistilBERT** (`distilbert-base-uncased`, Apache-2.0), Sanh, V., Debut, L., Chaumond, J., Wolf, T. (2019),
  arXiv:1910.01108; ONNX 8-bit conversion by `Xenova/distilbert-base-uncased` on Hugging Face.
- **Student Messy Handwritten Dataset (SMHD)**, CC BY-NC 4.0 (non-commercial). Nisa, H.,
  Thom, J., Ciesielski, V., Tennakoon, R. (2023). RMIT University.
  DOI 10.25439/rmt.24312715.v1. Hugging Face copy:
  https://huggingface.co/datasets/marfberg/Student-Messy-Handwritten-Dataset

## AI assistance

This project was developed with help from an AI assistant (Claude). A
detailed log will be kept in `docs/ai_usage_log.md` to match university
requirements.
