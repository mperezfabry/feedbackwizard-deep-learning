"""End-to-end smoke test using course files in the same formats as the real demo.

Builds, in a temp folder:
  gradebook.xlsx                 tabs "Period 1", "Period 2"; columns Name, ID + 3 assignments
  System Quiz Answer Key.csv     Question #, Answer
  Short Response Rubric.csv      Criteria, Percentage of Total, 1, 2, 3, 4
  stack.pdf                      quiz (1 misspelled name → HITL), short response, history paper
Then runs the graph with USE_LLM=0 and no demo delay, auto-answering interrupts.

    .venv/Scripts/python scripts/smoke_test.py            (from backend/)
"""

from __future__ import annotations

import csv
import os
import sys
import tempfile
import textwrap
from pathlib import Path

os.environ["USE_LLM"] = "0"
os.environ["OCR_FALLBACK"] = "off"
os.environ.setdefault("DEMO_MARKUP_DELAY", "0")
TMP = Path(tempfile.mkdtemp(prefix="grader-smoke-"))
os.environ["COURSE_DIR"] = str(TMP)
os.environ["JOBS_DIR"] = str(TMP / "jobs")
os.environ["PROFILE_DIR"] = str(TMP / "profile")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pymupdf  # noqa: E402
from make_answer_sheet import PAGE_H, PAGE_W, draw_answer_sheet  # noqa: E402

KEY = {1: "B", 2: "D", 3: "A", 4: "C", 5: "B", 6: "A", 7: "D", 8: "C", 9: "B", 10: "A"}


def build_course() -> None:
    from openpyxl import Workbook

    wb = Workbook()
    ws = wb.active
    ws.title = "Period 1"
    ws.append(["Name", "ID", "System Quiz", "Short Response", "History Paper", "Average"])
    for n, i in [("Demo Learner A", "1001"), ("Demo Learner B", "1002"), ("Demo Learner C", "1003")]:
        ws.append([n, i])
    ws2 = wb.create_sheet("Period 2")
    ws2.append(["Name", "ID", "System Quiz", "Short Response", "History Paper"])
    for n, i in [("Demo Learner D", "2001"), ("Demo Learner E", "2002"), ("Demo Learner F", "9999")]:
        ws2.append([n, i])
    wb.save(TMP / "gradebook.xlsx")

    with (TMP / "System Quiz Answer Key.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Question #", "Answer"])
        for q, a in KEY.items():
            w.writerow([q, a])

    with (TMP / "Short Response Rubric.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["Criteria", "Percentage of Total", "1", "2", "3", "4"])
        w.writerow(["Explains the pipeline", "50%", "Does not describe the system.",
                    "Names a few steps without explaining them.",
                    "Explains most pipeline steps such as OCR, classification, and grading.",
                    "Clearly explains how OCR, fuzzy matching, classification, grading and LLM feedback fit together."])
        w.writerow(["Evaluates design choices", "40%", "No evaluation.", "States opinions without reasons.",
                    "Explains why simple statistical models are used instead of an LLM.",
                    "Weighs the tradeoffs of deterministic models versus LLMs with specific reasons like cost and transparency."])
        w.writerow(["Spelling & grammar", "10%", "Many errors.", "Several errors.", "Few errors.", "No errors."])

    real_pdf = next(Path(__file__).resolve().parents[2].glob("FL.*Standards*.pdf"), None)
    if real_pdf:  # use the real state standards PDF when it's in the project root
        import shutil

        shutil.copy(real_pdf, TMP / real_pdf.name)
        return
    with (TMP / "standards.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "text"])
        w.writerow(["SS.HIST.1", "Analyze the causes and consequences of the American Revolution."])
        w.writerow(["SS.HIST.2", "Evaluate the economic effects of the Industrial Revolution on workers."])
        w.writerow(["ELA.W.1", "Write arguments supporting claims with clear reasons and relevant evidence."])


def text_page(doc, title: str, name: str, body: str) -> None:
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    page.insert_text((72, 60), title, fontsize=18, fontname="helv")
    page.insert_text((72, 100), f"Name: {name}    Period: 1", fontsize=13, fontname="helv")
    page.insert_textbox(pymupdf.Rect(72, 140, PAGE_W - 72, PAGE_H - 72), textwrap.dedent(body).strip(),
                        fontsize=12, fontname="helv", lineheight=1.5)


def build_stack() -> Path:
    doc = pymupdf.open()
    answers = dict(KEY) | {3: "B", 7: "A"}          # two wrong
    del answers[9]                                  # one blank
    draw_answer_sheet(doc.new_page(width=PAGE_W, height=PAGE_H), "System Quiz", 10, 4,
                      name="Demo Learne A", period="1", answers=answers)
    text_page(doc, "Short Response", "Demo Learner D", """
        The grading system uses OCR to read each scanned page and keeps the bounding box of every word.
        Then fuzzy matching conects the name on the paper to the class roster, and a logistic regression
        model decides which assignment it is. Bubble tests are graded with OpenCV and a lookup table.
        I think using simple statistical models instead of an LLM is smart because it is cheaper, faster,
        and the teacher can see exactly why a score was given. The LLM is only used for feedback, which
        is the one part that really needs language generation. Overall the design is transparent.
    """)
    text_page(doc, "History Paper", "Demo Learner F", """
        The American Revolution was caused by a growing conflict over taxation and representation.
        After the French and Indian War, Britain imposed new taxes such as the Stamp Act on the colonies.
        Colonists argued that taxation without representation violated their rights as Englishmen.
        These tensions led to protests, the Boston Tea Party, and eventually war in 1775.
        The consequences included independence and a new constitutional government.
    """)
    # Handwritten-style answer list, no title: "1. B, 2. D ..." with 2 wrong, lowercase, one missing.
    text_page(doc, "", "Demo Learner C", """
        1. B, 2. D, 3. A, 4. b
        5) B  6. A  7. C
        8.C  10. A
    """)
    # No printed title → must be classified by TF-IDF + LogisticRegression (or HITL).
    text_page(doc, "", "Demo Learner E", """
        This system reads scanned pages with OCR and uses fuzzy matching to connect names to the roster.
        Simple statistical models like logistic regression classify the assignment and OpenCV grades bubbles.
        The tradeoff of using deterministic models instead of an LLM is lower cost and more transparency.
    """)
    path = TMP / "stack.pdf"
    doc.save(path)
    return path


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    build_course()
    pdf = build_stack()
    print("course dir:", TMP)

    from langgraph.types import Command

    from app import course
    from app.graph import graph

    c = course.load(str(TMP))
    print("roster:", [(s["name"], s["period"]) for s in c["students"]])
    print("assignments:", [(a["title"], a["type"], bool(a.get("rubric")), len(a.get("answer_key", {}))) for a in c["assignments"]])

    cfg = {"configurable": {"thread_id": "smoke"}}
    inp = {"job_id": "smoke", "pdf_path": str(pdf), "course_dir": str(TMP)}
    n_ann = 0
    while True:
        intr = None
        for mode, chunk in graph.stream(inp, cfg, stream_mode=["updates", "custom"]):
            if mode == "custom" and chunk["type"] == "annotation":
                n_ann += 1
            elif mode == "custom" and chunk["type"] == "log":
                print("  log:", chunk["message"])
            elif mode == "updates" and "__interrupt__" in chunk:
                intr = chunk["__interrupt__"][0].value
        if not intr:
            break
        if intr["kind"] == "identify_student":
            pick = intr["candidates"][0]
            print(f"  HITL name: '{intr['raw_name']}' ({intr['confidence']}) → {pick['name']}")
            inp = Command(resume={"student_id": pick["student_id"]})
        else:
            pick = intr["candidates"][0]
            print(f"  HITL type: {[(c['title'], round(c['probability'], 2)) for c in intr['candidates']]} → {pick['title']}")
            inp = Command(resume={"assignment_id": pick["assignment_id"]})

    state = graph.get_state(cfg).values
    print(f"annotations streamed: {n_ann}")
    for sid, s in state["submissions"].items():
        print(f"  {sid}: {s.get('student_name')} [{s.get('period')}] {s.get('assignment_id')} "
              f"({s.get('classify_source')}) score {s.get('score')}/{s.get('max_score')}")
        if s.get("mcq"):
            print("     mcq:", " ".join(f"{i['question']}{i['marked'] or '-'}{'✓' if i['correct'] else '✗'}" for i in s["mcq"]))
        if s.get("spelling"):
            print("     spelling:", [(i["original"], i["suggestion"], i["verdict"]) for i in s["spelling"]])
        if s.get("essay"):
            e = s["essay"]
            print("     essay:", e["mode"], [(c["name"], c["level"]) for c in e["criteria"]], e.get("standard_id", ""))
    print("CSV:", state["csv_path"])
    print(Path(state["csv_path"]).read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
