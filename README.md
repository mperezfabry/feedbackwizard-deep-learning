# FeedbackWizard

A local-first grading assistant: it reads a stack of student papers, identifies who wrote each one
and which assignment it is, scores it against the teacher's answer key or rubric, drafts feedback,
and asks the teacher when it is unsure.

## The problem

Grading a mixed stack of paper work is slow and repetitive: sorting by student and assignment,
reading handwriting, applying the same key or rubric over and over, and writing useful comments.
FeedbackWizard automates the mechanical parts and keeps the teacher in charge of the result. Its
scores and feedback are drafts to review, not final judgments.

## Data boundary

- **Local by default.** OCR, classification, scoring, and template feedback run on your machine.
- **Model downloads.** Pretrained weights are downloaded on first use; this needs network access.
- **Claude is opt-in.** Generated feedback needs `USE_LLM=1` and your own API key, saved on the
  Profile page. The scan-reading retry also needs `OCR_FALLBACK=claude`. Saving or testing a key
  contacts Anthropic to verify it.
- **What Claude receives.** Feedback requests carry grading facts (scores, evidence sentences,
  spelling errors, prompt). The retry sends page images with the detected name header blacked out.
  This is best-effort de-identification: names written elsewhere on a page are not removed.
- **No login.** Run it only on your own machine, bound to localhost.
- **Demo with synthetic data only.** Uploads, gradebooks, handwriting samples, and trained adapters
  are sensitive. `.gitignore` excludes the default locations, but check what you commit.

## Screenshots

Actual local demo using synthetic learners, assignments and scores.

![Grading overview](docs/screenshots/overview.png)

![Gradebook](docs/screenshots/gradebook.png)

## How it works

A **Next.js** UI talks to a **FastAPI** server, which runs a **LangGraph** pipeline and streams
progress back over server-sent events.

```text
ingest_and_ocr → split_and_identify            (asks the teacher if the name is uncertain)
  for each paper:
    personal_ocr → verify_ocr → classify_assignment   (asks if the assignment is uncertain)
      ├─ multiple choice: grade_multiple_choice ──────────────┐
      └─ essay: spell_check_filter → rubric_or_rag_eval ──────┤
                                                    generate_feedback
export_csv
```

### Reading the page

- **Typed or digital PDFs** use the embedded text layer.
- **Printed text in scans** is located and read by docTR.
- **Handwriting** (lines docTR is unsure about) is read by **TrOCR**.
- **Per-learner adapters** (optional): if a learner has a trained model, handwritten lines are read
  again with it.

### The two models trained by this project

| Model | Task | Training data |
|---|---|---|
| **TrOCR + per-learner LoRA** (supervised model) | Transcribe one learner's handwriting | That learner's copy of a known script, with some lines held out |
| **TF-IDF + logistic regression** (baseline) | Decide which assignment a paper belongs to | Short examples built from assignment titles, prompts, keys, and rubrics |

These solve **different tasks**, so they are not compared head to head. A printed title or an
answer-list layout can identify the assignment before the classifier is needed.

Essay scoring uses MiniLM sentence embeddings against rubric level descriptions. Without a rubric,
the essay is compared with the closest standard. [docs/MODELS.md](docs/MODELS.md) explains every
model and algorithm.

## Teacher workflow

1. Add a gradebook (`.xlsx`, `.ods`, or `.csv`) on the Course page or point `COURSE_DIR` at a folder.
2. Add keys and rubrics:
   - Answer key columns: `Question #`, `Answer`
   - Rubric columns: `Criteria`, `Percentage of Total`, `1`, `2`, `3`, `4`
3. Upload one PDF or a set of page photos. Step mode optionally pauses before every pipeline node.
4. Answer any questions about uncertain names or assignments.
5. Review the marked pages, OCR text, scores, and feedback.
6. Correct scores in the Gradebook. Matched results are saved there automatically, so review them
   before using or sharing them.

## Setup

Requirements: Git, **Python 3.14**, and **Node.js 24**. Commands are for Windows PowerShell; run
them from the repository root.

```powershell
git clone https://github.com/mperezfabry/feedbackwizard-deep-learning.git FeedbackWizard
cd FeedbackWizard
```

### Backend

```powershell
cd backend
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.lock.txt
```

On macOS or Linux, use `python3.14 -m venv .venv` and `.venv/bin/python`.

### Frontend

```powershell
cd frontend
npm ci
```

No `.env` file is needed for the default local setup. See `backend/.env.example` and
`frontend/.env.local.example` for optional settings.

### Synthetic smoke test

```powershell
cd backend
.venv\Scripts\python scripts\smoke_test.py
```

It builds a made-up class, key, rubric, and typed paper stack in a temporary folder, runs the
pipeline with Claude off, and answers the review questions automatically. The first run downloads
the embedding model. The submission smoke test processed five synthetic pages, streamed 35 annotations, and exported grades. It checks the workflow, not grading or OCR accuracy; the typed PDF fixture does not exercise handwriting recognition.

### Optional: download scan models in advance

Scans and photos need the docTR and TrOCR weights, which otherwise download on the first scan:

```powershell
cd backend
.venv\Scripts\python -c "from app import ocr_local; ocr_local.warm_up()"
```

## Run

Terminal 1:

```powershell
cd backend
.venv\Scripts\python -m uvicorn app.server:app --host 127.0.0.1 --port 8000
```

Terminal 2:

```powershell
cd frontend
npm run dev
```

Open **http://localhost:3001**. The API is at **http://localhost:8000**.

**Demo data:** the smoke test prints a `course dir:` path. Before starting the backend, set
`$env:COURSE_DIR="<that path>"`, then upload `stack.pdf` from that folder in the UI.

## Project structure

```text
.
├── backend/
│   ├── app/
│   │   ├── nodes/            # LangGraph pipeline steps
│   │   ├── graph.py          # pipeline wiring
│   │   ├── server.py         # FastAPI endpoints and event stream
│   │   ├── ocr_local.py      # docTR + TrOCR
│   │   ├── handwriting.py    # per-learner LoRA
│   │   └── course.py         # gradebook, key, and rubric loading
│   ├── data/                 # synthetic examples; runtime data is ignored
│   ├── scripts/              # smoke test, answer sheets, standards
│   └── requirements.lock.txt
├── frontend/
│   ├── app/                  # Next.js pages
│   ├── components/
│   ├── lib/
│   └── package-lock.json
└── docs/
    ├── MODELS.md
    └── screenshots/
```

## Limitations

- OCR can be wrong, including fluent but incorrect handwriting transcriptions.
- The assignment classifier has very few training examples.
- Rubric scoring by embedding similarity is a heuristic and needs teacher judgment.
- Job state is held in memory and does not survive a backend restart.
