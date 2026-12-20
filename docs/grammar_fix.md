# Grammar and context fixes: method and measured results

The website applies two fixes automatically after the recognizer has read the page, and shows the result **side by
side**: the left box is exactly what the model read, the right box has the fixes (and is editable; Copy and Download
use it).

| Fix | What it does | Download |
| --- | --- | --- |
| Language-model word fix | A small masked language model (DistilBERT, uncased, 8-bit) chooses between dictionary words close to each unknown word | about 66 MB, once; starts when you press "Read handwriting" |
| Tidy rules | No space before `, . ; : ! ? )`, contractions glued (`don ' t` becomes `don't`), lone `i` becomes `I`, capital letter at the start and after `. ! ?` | none |

While the language model is still working the right box shows the tidied text, with a progress note. If the
model cannot be loaded (for example `site/lm/` was removed), the right box falls back to the plain dictionary fix
and says so.

## How the language-model step works

1. Find words the dictionary does not know (3+ letters, no apostrophe). Capitalised words in the middle of a
   sentence are left alone because they are usually names.
2. Take up to 6 dictionary words within 2 edits (closest first, then most frequent).
3. Score every candidate and the original word with the language model: mask the word, show it the 14 word pieces
   on each side (this line plus the lines before and after), and add up the log-probability of the word's pieces.
4. `score = LM log-probability - 5 x edit distance + 0.1 x log(word frequency)`. The best candidate replaces the
   word only if it beats the original by more than 1.
5. Capitalisation of the original word is kept.

It only touches words that are not in the dictionary. A wrong word that happens to be a real word ("form" for
"from") is not found, and grammar such as verb agreement is not corrected. "Grammar" here means spelling and
punctuation in context, not a full grammar checker.

## How it was measured

* Recognizer: the exported `site/model/model.onnx` (trained for 40 epochs, see the README).
* Settings (`5`, `0.1`, `1`, minimum length 3, skip names) were chosen on the IAM and SMHD **validation** lines.
  The score landscape is flat around them: every setting with an edit weight of 4 to 6 and a margin of 0 or 1
  landed within 0.2 points of the others on both validation sets, so the choice is not a fragile optimum.
* The test lines were scored once with those settings. IAM test is the full split (2,915 lines). SMHD test is the
  201 test-split lines from SMHD pages 1 to 120 (not the 661 lines of the full test split, so the absolute SMHD
  numbers are lower than in the README's table; compare rows within a table only).
* Text is compared after normalising spacing around punctuation on both sides, because the datasets' transcripts
  put spaces before punctuation (` , `).

Character error rate (CER) / word error rate (WER), lower is better:

| Set | Model only | Plain dictionary fix | Language-model fix |
| --- | --- | --- | --- |
| IAM validation (976 lines, used to tune) | 4.24 / 17.63 | 3.87 / 13.44 | 3.36 / 12.48 |
| SMHD validation (191 lines, used to tune) | 6.15 / 23.11 | 6.46 / 20.26 | 5.59 / 19.37 |
| **IAM test (2,915 lines)** | 6.39 / 23.37 | 5.93 / 18.01 | **5.34 / 16.94** |
| **SMHD test (201 lines)** | 4.82 / 19.12 | 4.15 / 15.56 | **3.85 / 14.70** |

On the test lines, among the lines the language model changed, the word-level error went down on 1,168 IAM lines
and up on 24 (363 unchanged in score); on SMHD it went down on 51 lines, up on 14 (18 the same).

The plain dictionary fix raises CER on SMHD validation (6.15 to 6.46) while lowering WER, because it also rewrites
names and rare words. The language-model step does not do that on any of the four sets.

### The tidy rules

These rules make text look more like normal writing, not more like the transcript, so a transcript-based score is
the wrong judge. Because they are always applied on the right side, the untouched text stays on the left. Measured against the transcripts anyway, on SMHD validation (lines in reading order), the
capital-letter rules cost about 0.2 points CER and 0.6 points WER, because writers do not always capitalise and the
recognizer sometimes sees a full stop that is not there. The IAM lines are shuffled, so the "capital at the start
of a line after a full stop" rule cannot be judged there. That is why the original text is always shown beside it.

### Speed

In headless Chrome on the sandbox CPU, with one thread, checking 16 lines with 9 corrections took about 5 seconds
once the model had loaded (the first check of 24 lines, including starting the model from a local server, took 6.5
seconds). A phone will be slower, and the first download is 66 MB. The page text is shown immediately; the fixed text
replaces it when the check finishes.

## Reproduce

```bash
python -m scripts.evaluate_context --iam --smhd data/processed/smhd_lines --split validation
python -m scripts.evaluate_context --iam --smhd data/processed/smhd_lines --split test      # look once
node --test tests/js/site.test.mjs tests/js/context.test.mjs
```

`src/context_fix.py` is the Python reference. `site/js/context.js` is the browser version; the JavaScript tests
check its tokenizer, tidy rules and candidate search against fixtures written by the Python code, and the
browser output on 40 real recognizer lines (12 corrections) was identical to the Python output. On a third page
(SMHD 0013) one word differed ("southest" became "southwest" in the browser and "southeast" in Python): the
two are a near tie, and the 8-bit model's arithmetic differs slightly between the two runtimes.
