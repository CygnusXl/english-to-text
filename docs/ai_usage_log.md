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
