# Sample pages

Three pages from the **test split** of the Student Messy Handwritten Dataset (SMHD), with the dataset's own
transcriptions, so you can try the site without a photo of your own.

- Source: <https://huggingface.co/datasets/marfberg/Student-Messy-Handwritten-Dataset>
- License: CC BY-NC 4.0 (attribution, non-commercial use only). Authors: Nisa, H., Thom, J., Ciesielski, V., Tennakoon, R. (2023), RMIT University, DOI 10.25439/rmt.24312715.v1.
- Why these three: they are the first three test pages in page order (`0006`, `0013`, `0016`), not hand-picked for
  being easy. SMHD is split by page (`src/smhd.py`, `split_of`), so the model never trained on them and they were
  not used to choose the checkpoint.
- In the `.txt` files a `#` marks a crossed-out word that the dataset did not transcribe, and punctuation is
  separated by spaces. The site's output will not match character for character.
