# AI usage log

This log records where an AI assistant (Claude) helped with this project. Entries are added
per work session. Earlier sessions (for example the Streamlit walkthrough app) are not
recorded in this file.

## 2026-12-19: recognizer, training and evaluation code

**What the assistant did**

- Wrote `src/vocabulary.py`, `src/preprocess.py`, `src/augment.py`, `src/model.py`,
  `src/decode.py`, `src/correct.py`, `src/dataset.py`, `src/smhd.py`, `src/train.py`,
  `src/evaluate.py`, and added `corpus_cer` / `corpus_wer` to `src/metrics.py`.
- Connected the recognizer to the app (`src/recognizer.py`, a sidebar switch in `app.py`).
- Wrote tests (`tests/test_vocabulary_preprocess.py`, `tests/test_model_decode.py`,
  `tests/test_smhd.py`) and updated the README.
- Looked up datasets for messy English handwriting (IAM, SMHD, GNHK, Imgur5K) and read the
  SMHD dataset card and repository listing.

**What was checked, and how**

- The unit tests pass on synthetic data.
- SMHD page cutting was checked on 6 real pages: all 6 were cut into the expected number of
  lines, and the crops were inspected by eye against their transcript lines.
- A 2-epoch training run on those 6 pages worked end to end. It reached 100% CER, as expected
  for so little data. It says nothing about model quality.

**Not yet done**

- No real training run on IAM + SMHD, and no accuracy measured on real handwriting.
- Whether the SymSpell correction step helps or hurts has not been measured.

**Student decisions and responsibilities**

- Choosing the datasets and the IAM + SMHD mix, running the training, and reporting results.
- Reviewing the generated code before submitting it.


## 2026-12-19: GitHub Pages website and line-detection check

**What the AI did**

- Wrote the static website in `site/` (OpenCV.js + ONNX Runtime Web + a dictionary step), the model export
  script `scripts/export_onnx.py`, the Pages workflow `.github/workflows/pages.yml`, and tests
  (`tests/js/site.test.mjs`, new cases in `tests/test_line_detection.py`).
- Added `detect_lines_adaptive` to `src/line_detection.py` after measuring that the existing detector found
  the exact line count on only 26 of 60 SMHD pages.

**What was checked, and how**

- Line counts were compared with the transcript line counts on 120 SMHD pages (the clipping setting was chosen
  on the first 60 and confirmed on the other 60); results are in the README.
- The ONNX export matches PyTorch (logit difference about 6e-8), and the browser runtime matches PyTorch.
- The JavaScript line detector gives the same boxes as the Python one; the JavaScript word corrector agrees
  with SymSpell on 300 of 300 noisy words.
- The site ran end to end in headless Chrome with a random-weight model (page cleaned, 19 lines found and
  fed through the network). Its text was meaningless, as expected for random weights.

**Not yet done**

- No trained model, so no accuracy on real handwriting, and the website has not been tried with one.
- Not tested on phone photos or on a phone browser; the SMHD pages are flatbed scans.
- The workflow has not been run on GitHub.

**Student decisions and responsibilities**

- Training, exporting and committing the model, enabling Pages, and checking the result on your own handwriting.


## 2026-12-20: Sample pages, results, and cleanup after training

**What the AI did**

- Added three SMHD test-split sample pages and a picker to the website (`site/samples/`). They are the first three
  test-split pages in page order, not chosen for being easy.
- Removed the Streamlit app (`app.py`, `.streamlit/`, `requirements.txt`), the module only it used
  (`src/recognizer.py`), and empty placeholder files, as the student decided. The packages the app needed were
  moved into `requirements-train.txt`.
- Wrote the README "Results" section from the numbers the student's own run printed.

**What the student did**

- Trained the model (40 epochs, 5.78% best SMHD validation CER at epoch 35), scored the test splits
  (IAM 6.45% CER / 21.80% WER, SMHD 7.58% / 23.14% model only), exported the ONNX model and tried the site.

**Caveats**

- One run, no tuning. The test lines were cut using their transcripts, so full-page accuracy is lower. No phone
  photos have been measured.
