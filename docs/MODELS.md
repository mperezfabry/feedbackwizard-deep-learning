# Models and evaluation

FeedbackWizard separates document reading, assignment identification, scoring and feedback. Each component solves a different problem.

| Component | Job | What this project fits |
| --- | --- | --- |
| OpenCV + PyMuPDF | Rectify photos, detect bubbles and read embedded PDF text | No learned weights |
| docTR | Locate words and read printed text in scans | Pretrained models |
| TrOCR | Transcribe cropped lines of handwriting | Pretrained base model |
| TrOCR + LoRA | Adapt transcription to a writer using line images paired with known text | One optional local adapter per learner; see `backend/app/training.py` |
| TF-IDF + logistic regression | Identify the assignment when the title or answer format is inconclusive | Lightweight classifier fitted from course materials or supplied examples |
| MiniLM + FAISS | Rank rubric descriptions and retrieve relevant standards | Pretrained embeddings plus a local similarity index |
| Feedback generator | Draft comments that the teacher reviews | Templates by default; optional external LLM, not used in the synthetic test |

## Prior work

- [docTR](https://github.com/mindee/doctr) demonstrates document OCR that separates detection from text recognition. Its geometry lets the UI draw overlays on the source page.
- [TrOCR (Li et al.)](https://arxiv.org/abs/2109.10282) uses a vision encoder and text decoder to transcribe images of text. FeedbackWizard applies the handwritten checkpoint to cropped lines rather than prompting one large model to grade a whole page.
- [LoRA (Hu et al.)](https://arxiv.org/abs/2106.09685) adapts pretrained models with a small set of learned parameters. The project applies that idea to handwriting, retaining the base recognizer and fitting local writer-specific adapters.
- [Sentence-BERT (Reimers and Gurevych)](https://arxiv.org/abs/1908.10084) motivates the use of sentence embeddings for similarity. Here similarity is a scoring and retrieval heuristic, not a substitute for teacher judgment.

## How to read the tests

The synthetic smoke test checks an end-to-end run: PDF reading, assignment matching, bubble and written answers, rubric and standards scoring, annotations and grade export. It uses template feedback and a synthetic class. It is not an OCR-accuracy benchmark.

For handwriting accuracy, compare **unadapted TrOCR** and **adapted TrOCR** on the same held-out line crops with identical preprocessing and decoding. Report character error rate and word error rate, the number of writers and lines, and the split strategy. An adapter evaluated on a different page from a known writer answers a different question from evaluation on a new writer. Do not use the TF-IDF assignment classifier as an OCR baseline. No real samples, individual scores, or learned student adapters are included in this submission.
