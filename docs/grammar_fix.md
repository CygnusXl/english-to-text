# Grammar and context fixes: method and measured results

The website applies its fixes automatically after the recognizer has read the page, and shows the result **side by
side**: the left box is exactly what the model read, the right box has the fixes. Every word the fixer changed is
highlighted (hover for the original; a list of all changes sits under the box). The right box can be edited with the
"Edit text" button, which drops the highlights; Copy and Download use the right box.

| Fix | What it does | Download |
| --- | --- | --- |
| Language-model word fix | A small masked language model (DistilBERT, uncased, 8-bit) re-checks words in three passes, see below | about 66 MB, once; starts when you press "Read handwriting" |
| Tidy rules | No space before `, . ; : ! ? )`, contractions glued (`don ' t` becomes `don't`), lone `i` becomes `I`, capital letter at the start and after `. ! ?` | none |

While the language model is still working the right box shows the tidied text with a progress note. If the model
cannot be loaded (for example `site/lm/` was removed), the right box falls back to the plain dictionary fix, with the
changed words highlighted, and says so.

## The three passes

Each pass works on the output of the one before and never touches a word an earlier pass changed. In every pass a
candidate replaces the word only if `score(candidate) - score(word)` is above a margin, where
`score = log P(candidate | surrounding words and lines) - edit weight x edits - split weight x spaces + frequency weight x log(frequency)`.
The language model sees up to 14 word pieces on each side, from this line and the lines before and after.
Capitalised words in the middle of a sentence (names) are left alone.

1. **Unknown words** (not in the dictionary, 3+ letters, no apostrophe). Candidates: up to 6 dictionary words within
   2 edits, and for tokens of 5+ letters up to 3 ways of cutting them into 2 or 3 common words
   ("isnoone" becomes "is no one"). Edit weight 5, split weight 3, margin 1.
2. **Rare words**: words that are in the dictionary but rank 12,000th or lower in frequency, such as "jour". Same
   candidates as pass 1 (no splitting), edit weight 3, margin 6. The word keeps its own frequency, so a genuine rare
   word is only replaced when the sentence clearly calls for something else.
3. **Common words that are a single word piece**: one masked pass per word, compared with up to 8 alternatives one edit
   away that are also single word pieces ("four" becomes "your"). Edit weight 2, margin 6.

It is not a full grammar checker: it does not fix verb agreement, and it cannot repair a misread word that is far
from the right one (for example "profert" for "protest" in a line with little context).

## How it was measured

* Recognizer: the exported `site/model/model.onnx` (trained for 40 epochs, see the README).
* The settings above were chosen on the IAM and SMHD **validation** lines. Each pass was added only after it improved
  the validation numbers, and the gains from passes 2 and 3 are small (see the table).
* IAM test is the full split (2,915 lines). SMHD test is the 201 test-split lines from SMHD pages 1 to 120 (not the
  661 lines of the full split), so compare rows within a table only.
* **The test lines were looked at twice**: once for the first version (pass 1 without splitting) and once for this
  final version. The settings of this version were fixed on validation before the second look.
* Text is compared after normalising spacing around punctuation on both sides, because the datasets' transcripts
  put spaces before punctuation (` , `).

Character error rate (CER) / word error rate (WER), lower is better:

| Set | Model only | Plain dictionary fix | First version (pass 1 only) | **Final (3 passes + splitting)** |
| --- | --- | --- | --- | --- |
| IAM validation (976 lines, used to tune) | 4.24 / 17.63 | 3.87 / 13.44 | 3.36 / 12.48 | 3.31 / 12.06 |
| SMHD validation (191 lines, used to tune) | 6.15 / 23.11 | 6.46 / 20.26 | 5.59 / 19.37 | 5.43 / 18.58 |
| **IAM test (2,915 lines)** | 6.39 / 23.37 | 5.93 / 18.01 | 5.34 / 16.94 | **5.16 / 15.88** |
| **SMHD test (201 lines)** | 4.82 / 19.12 | 4.15 / 15.56 | 3.85 / 14.70 | **3.72 / 13.93** |

On a messy page photographed by the student (not part of any measurement), the model misread "isnoone", "jou", "jour"
and "rne"; the three passes turned them into "is no one", "you", "your" and "one". Words that are far from the right
one ("profert", "gufzestion") and misreads that happen to be sensible words in context ("ne" in "there is ne one") are
still wrong, so the biggest remaining error source is the recognizer, not the fixer.

The plain dictionary fix raises CER on SMHD validation (6.15 to 6.46) while lowering WER, because it also rewrites
names and rare words. The language-model fixer lowers CER on all four sets.

### The tidy rules

These rules make text look more like normal writing, not more like the transcript, so a transcript-based score is
the wrong judge. Because they are always applied on the right side, the untouched text stays on the left. Measured against the transcripts anyway, on SMHD validation (lines in reading order), the
capital-letter rules cost about 0.2 points CER and 0.6 points WER, because writers do not always capitalise and the
recognizer sometimes sees a full stop that is not there. The IAM lines are shuffled, so the "capital at the start
of a line after a full stop" rule cannot be judged there. That is why the original text is always shown beside it.

### Speed

In headless Chrome on the sandbox CPU, with one thread, the three passes took about 6 seconds for a 19-line page and
11 seconds for 16 dense IAM lines, once the model had loaded. A phone will be slower, and the first download is 66 MB.
The page text is shown immediately; the fixed text replaces it when the passes finish.

## Reproduce

```bash
python -m scripts.evaluate_context --iam --smhd data/processed/smhd_lines --split validation
python -m scripts.evaluate_context --iam --smhd data/processed/smhd_lines --split test      # look once
node --test tests/js/site.test.mjs tests/js/context.test.mjs
```

`src/context_fix.py` is the Python reference. `site/js/context.js` is the browser version; the JavaScript tests
check its tokenizer, tidy rules, candidate search and splitting against fixtures written by the Python code. In
headless Chrome the browser's fixed lines and highlighted words were identical to the Python output on four sets
(24 SMHD lines, 16 IAM lines, 13 lines from the student's screenshot and 19 lines from the student's photo, 32
changed words in all). A different near-tie can come out the other way, because the 8-bit model's arithmetic differs
slightly between the two runtimes (an earlier version differed on one word, "southest", out of about 25).
