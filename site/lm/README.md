# Language model for the "use the surrounding sentence" fix

Files in this folder are loaded by the website when the first page is read.

* `distilbert-mlm-quantized.onnx` (about 66 MB; get it with `python -m scripts.fetch_lm`): `onnx/model_quantized.onnx` from the Hugging Face repository
  `Xenova/distilbert-base-uncased`, which is `distilbert-base-uncased` converted to ONNX with 8-bit weights.
* `vocab.txt`: the uncased BERT word-piece vocabulary of the same model.

Model: DistilBERT, Sanh, Debut, Chaumond and Wolf (2019), "DistilBERT, a distilled version of BERT: smaller,
faster, cheaper and lighter", arXiv:1910.01108. Licence: Apache-2.0. The files are unchanged copies.

They are stored in the repository (not downloaded from a third-party host at run time) so the site keeps working
offline and no outside service is needed. If the file size is a problem for your host, delete this folder: the
option then falls back to the plain dictionary fix and says so, and the rest of the site works.
