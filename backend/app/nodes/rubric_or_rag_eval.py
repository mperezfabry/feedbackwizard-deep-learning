"""Node 5 — score an essay against a 4-level rubric, or against the closest State Standard.

Everything here is embedding similarity with all-MiniLM-L6-v2 — no LLM.

Rubric CSV shape (see app/course.py):  Criteria | Percentage of Total | 1 | 2 | 3 | 4
For each criterion:
  1. Evidence = the top-3 essay sentences most similar to "<criterion>: <level-4 text>".
  2. Absolute level  = top similarity mapped linearly from [SIM_LO, SIM_HI] onto 1..4
     ("how strongly does the essay address this criterion at all?").
  3. Relative level  = the level descriptor (1..4) the evidence is most similar to
     ("which description does the writing sound like?").
  4. Level = rounded mean of the two; points = weight_pct × level / 4.
Criteria whose name mentions spelling/grammar/conventions/mechanics are scored
from the spelling node's student-error rate instead (errors per 100 words).

Thesis: among sentences in the first ~30% of the essay, the one most similar to
the prompt; with no prompt, the early sentence most similar to the rest of the essay (the one that
best sums it up; a bare title is too thin to compare against). Below THESIS_OK it's "thesis_weak".

No rubric → FAISS (inner product on normalized vectors = cosine) retrieves the
closest standard and the essay is scored 1..4 on alignment + thesis.

SIM_LO / SIM_HI / THESIS_OK are the defaults (harshness 50); the Harshness slider on the Profile page
shifts them per job — see app/profile.py:thresholds().
"""

from __future__ import annotations

import functools
import re

from app import course, profile
from app.config import settings
from app.nodes.common import (
    ann_id, assignment, current, emit, emit_annotation, join_words, line_boxes, traced, words_for,
)
from app.state import Annotation, CriterionScore, EssayEval, GraderState, Word

SIM_LO, SIM_HI = 0.15, 0.60
THESIS_OK = 0.45
SENT_RE = re.compile(r"[^.!?]+[.!?]+|[^.!?]+$")
CONVENTIONS_RE = re.compile(r"spell|grammar|convention|mechanic|punctuat", re.I)


@functools.lru_cache(maxsize=1)
def _encoder():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.embedding_model)


CENTROID_SHIFT = 0.20     # thesis scale shift when there is no prompt (see the thesis block)

def embed(texts: list[str]):
    return _encoder().encode(texts, normalize_embeddings=True, convert_to_numpy=True)


def _embed_cached(texts: tuple[str, ...]):
    """Embeddings for the standards table, cached on disk (1,400 benchmarks ≈ 20 s on CPU, once)."""
    import hashlib

    import numpy as np

    h = hashlib.sha1(("\n".join(texts) + settings.embedding_model).encode()).hexdigest()[:16]
    path = settings.data_dir / "standards" / f"emb-{h}.npy"
    if path.exists():
        return np.load(path)
    vecs = embed(list(texts)).astype("float32")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, vecs)
    return vecs


@functools.lru_cache(maxsize=4)
def _standards_index(texts: tuple[str, ...]):
    import faiss

    vecs = _embed_cached(texts)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)
    return index


def retrieve_standards(text_vec, standards: list[dict], k: int = 3) -> list[tuple[dict, float]]:
    index = _standards_index(tuple(s.get("embed_text") or f'{s["id"]}: {s["text"]}' for s in standards))
    sims, ids = index.search(text_vec.reshape(1, -1).astype("float32"), min(k, len(standards)))
    return [(standards[int(i)], float(s)) for s, i in zip(sims[0], ids[0])]


def describe_standard(std: dict) -> str:
    """'SS.8.E.2.2 — Grade 8 · Economics · Standard: … · Benchmark: …' (falls back to id: text)."""
    if not std.get("standard_code"):
        return f'{std["id"]} — {std["text"]}'
    parts = [f'Grade {std["grade"]}', std["strand"], f'Standard {std["standard_code"]}: {std["standard_text"]}']
    if std.get("benchmark_text"):
        parts.append(f'Benchmark: {std["benchmark_text"]}')
    return f'{std["id"]} — ' + " · ".join(parts)


def _abs_level(sim: float, lo: float = SIM_LO, hi: float = SIM_HI) -> float:
    frac = max(0.0, min(1.0, (sim - lo) / (hi - lo)))
    return 1 + 3 * frac


def _conventions_level(errors: int, words: int, rates: tuple[float, float, float] = (1, 3, 6)) -> int:
    rate = errors / max(words, 1) * 100
    return 4 if rate < rates[0] else 3 if rate < rates[1] else 2 if rate < rates[2] else 1


def _sentences(words: list[Word]) -> list[tuple[str, list[Word]]]:
    text, spans = join_words(words)
    out = []
    for m in SENT_RE.finditer(text):
        s, e = m.span()
        ws = [w for w, (a, b) in zip(words, spans) if a < e and b > s]
        sent = " ".join(m.group().split())
        if len(sent.split()) >= 4 and ws:
            out.append((sent, ws))
    return out


def _mark(sid: str, key: str, kind: str, ws: list[Word], label: str, detail: str) -> Annotation:
    return emit_annotation(
        {
            "id": ann_id(sid, key),
            "submission_id": sid,
            "page": ws[0]["page"],
            "kind": kind,  # type: ignore[typeddict-item]
            "boxes": line_boxes(ws),
            "label": label,
            "detail": detail,
        }
    )


@traced("rubric_or_rag_eval")
def rubric_or_rag_eval(state: GraderState) -> dict:
    import numpy as np

    sub = current(state)
    sid = sub["submission_id"]
    spec = assignment(state, sub["assignment_id"])
    sents = _sentences(words_for(state, sub, body=True))
    th = profile.thresholds(state.get("grading"))
    lo, hi, bias = th["sim_lo"], th["sim_hi"], th["level_bias"]

    def lvl(x: float) -> int:
        return max(1, min(4, int(round(x + bias))))
    annotations: list[Annotation] = []
    if not sents:
        emit({"type": "log", "level": "warn", "message": f"{sid}: no essay text found"})
        return {"submissions": {sid: {"score": 0.0, "max_score": 0.0}}}

    S = embed([s for s, _ in sents])                       # (n, 384), normalized
    n_words = sum(len(s.split()) for s, _ in sents)
    n_student_err = sum(i["verdict"] == "student_error" for i in sub.get("spelling", []))

    # ---- thesis ---------------------------------------------------------------
    head = max(1, int(len(sents) * 0.3))
    if spec.get("prompt"):
        # with a prompt: the early sentence that answers it best
        t_sims = S[:head] @ embed([spec["prompt"]])[0]
        weak_msg = "Thesis is vague or drifts from the prompt — state your claim directly."
    else:
        # no prompt (a bare title like "History Paper" says nothing): the early sentence that best sums
        # up the REST of the essay — similarity to the mean of all the other sentences
        tot = S.sum(axis=0)
        t_sims = np.array([float(S[i] @ ((tot - S[i]) / (np.linalg.norm(tot - S[i]) or 1.0))) if len(S) > 1 else 0.0
                           for i in range(head)])
        weak_msg = "No sentence up front sums up what the essay argues — state your main claim early."
    # Similarity to the rest of the essay runs ~0.2 higher than similarity to a prompt, so that scale is
    # shifted (provisional, until calibrated against hand-graded essays).
    shift = 0.0 if spec.get("prompt") else CENTROID_SHIFT
    t_i = int(np.argmax(t_sims))
    thesis_sim = float(t_sims[t_i])
    strong = thesis_sim >= th["thesis_ok"] + shift
    annotations.append(
        _mark(sid, "thesis", "thesis_strong" if strong else "thesis_weak", sents[t_i][1],
              "Thesis" if strong else "Thesis?", "Clear thesis." if strong else weak_msg)
    )

    criteria: list[CriterionScore] = []
    rubric = spec.get("rubric")
    evaluation: EssayEval

    if rubric:
        for c in rubric["criteria"]:
            w = float(c["weight_pct"])
            if CONVENTIONS_RE.search(c["name"]):
                level = _conventions_level(n_student_err, n_words, th["conv_rates"])
                evidence = f"{n_student_err} spelling errors in {n_words} words"
            else:
                levels = [c["levels"].get(str(k), "") for k in (1, 2, 3, 4)]
                q = embed([f'{c["name"]}: {levels[3] or c["name"]}'])[0]
                sims = S @ q
                top = np.argsort(-sims)[:3]
                abs_lvl = _abs_level(float(sims[top[0]]), lo, hi)
                L = embed([lv or c["name"] for lv in levels])  # (4, d)
                rel_lvl = 1 + int(np.argmax((S[top] @ L.T).mean(axis=0)))
                level = lvl((abs_lvl + rel_lvl) / 2)
                evidence = sents[int(top[0])][0]
                annotations.append(
                    _mark(sid, f"crit-{c['id']}", "highlight", sents[int(top[0])][1], f"{c['name']} {level}/4",
                          f"{c['name']}: level {level} — {levels[level - 1]}")
                )
            criteria.append({"criterion_id": c["id"], "name": c["name"], "level": level, "weight_pct": w,
                             "score": round(w * level / 4, 2), "max_points": w, "evidence": evidence})
        evaluation = {"mode": "rubric", "criteria": criteria}
    else:
        stds = course.standards(state.get("course_dir"))
        doc_vec = S.mean(axis=0)
        doc_vec /= np.linalg.norm(doc_vec) or 1.0
        top = retrieve_standards(doc_vec, stds, k=3)
        std, std_sim = top[0]
        emit({"type": "log", "message": f"{sid}: closest standards " + ", ".join(f'{s["id"]} ({v:.2f})' for s, v in top)})
        sims = S @ embed([std.get("embed_text") or std["text"]])[0]
        i = int(np.argmax(sims))
        align_lvl = lvl(_abs_level(std_sim, lo, hi))
        thesis_lvl = lvl(_abs_level(thesis_sim, lo + shift, hi + shift))
        criteria = [
            {"criterion_id": "standard", "name": f"Alignment: {std['id']}", "level": align_lvl, "weight_pct": 50.0,
             "score": 50.0 * align_lvl / 4, "max_points": 50.0, "evidence": sents[i][0]},
            {"criterion_id": "thesis", "name": "Thesis", "level": thesis_lvl, "weight_pct": 50.0,
             "score": 50.0 * thesis_lvl / 4, "max_points": 50.0, "evidence": sents[t_i][0]},
        ]
        annotations.append(_mark(sid, "std", "margin_note", sents[i][1], std["id"],
                                 f"Closest standard: {describe_standard(std)}"))
        evaluation = {"mode": "standard", "criteria": criteria, "standard_id": std["id"],
                      "standard_text": describe_standard(std), "standard_similarity": std_sim,
                      "standard_candidates": [{"id": s["id"], "similarity": round(v, 3)} for s, v in top]}

    evaluation.update(thesis_sentence=sents[t_i][0], thesis_score=thesis_sim)
    score = round(sum(c["score"] for c in criteria), 2)
    max_score = round(sum(c["max_points"] for c in criteria), 2)
    patch = {"essay": evaluation, "score": score, "max_score": max_score}
    emit({"type": "submission", "submission": {"submission_id": sid, **patch}})
    return {"submissions": {sid: patch}, "annotations": annotations}
