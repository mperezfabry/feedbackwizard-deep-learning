"""Reader for handwritten multiple-choice answer lists on ruled paper: one "N) L" per line.

    1) A
    2) C          ← the usual student answer sheet: numbers down the margin, one letter each
    3) C

General OCR does badly here: the marks are small, a handwritten C looks like "(", and the ")"
strokes run into the next line. But the layout is predictable, so this module reads it directly:

  1. INK MASK. Pen/pencil = darker than the local background (41 px median blur) and not blue
     (ruled lines) or red (margin line); faint show-through from the back of the sheet stays below
     the darkness threshold. Specks under MIN_AREA px are dropped.
  2. ROWS. The blue rules are found as peaks of "blueness" per pixel row (scipy find_peaks); each
     ink stroke (connected component) belongs to the rule gap its centre falls in. Writing that
     straddles a rule is fine: whole strokes are assigned, never sliced. Unruled paper: strokes
     are clustered by their centre height instead.
  3. LAYOUT TEST. In each row, strokes are grouped left→right wherever there's a clear gap. An
     answer row is [number group(s)] gap [one small letter group], all within the left part of the
     page; a lone number group is a blank answer. The page counts as an answer list only if at least
     MIN_ROWS rows below the Name/Period/Date header look like that (essay lines are far wider).
  4. LETTERS. Each letter is cropped and scored by TrOCR against the allowed letters only ("A".."E"),
     teacher-forced: log P(letter | image). The decoder's language model prefers some letters
     regardless of the image (it said "A" for nearly everything), so the same scores on a blank
     image are subtracted first (calibration). Confidence = softmax of the calibrated scores.
  5. NUMBERS come from the ruled line each answer sits on (first answer line = 1): the format is
     one answer per line, and reading "10)" with its tail through the next line is far less
     reliable. Using the line (not a running count) means an unreadable row leaves a gap instead of
     shifting every later answer onto the wrong question.

Output: OCR words "N)" + "L" with their own boxes, which grade_multiple_choice already parses.
"""

from __future__ import annotations

import functools

import numpy as np

from app.state import BBox, Word

MIN_AREA = 25            # px (at the 150 dpi render): smaller ink specks are noise
MIN_ROWS = 4             # answer-shaped rows needed before a page is treated as an answer list
MAX_EXTENT = 0.45        # an answer row's ink must end within this fraction of the page width
LETTERS = "ABCDE"


def _ink(bgr):
    import cv2

    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bg = cv2.medianBlur(g, 41).astype(np.int16)
    b, r = bgr[:, :, 0].astype(np.int16), bgr[:, :, 2].astype(np.int16)
    ink = ((bg - g.astype(np.int16)) > 45) & ~((b - r) > 18) & ~((r - b) > 30)
    return ink.astype(np.uint8)


def _rules(bgr) -> list[int]:
    import cv2
    from scipy.signal import find_peaks

    H, W = bgr.shape[:2]
    b, r = bgr[:, :, 0].astype(np.float32), bgr[:, :, 2].astype(np.float32)
    d = (b - r)[:, int(0.3 * W):int(0.9 * W)].mean(1)
    d = d - cv2.blur(d.reshape(-1, 1), (1, 61)).ravel()
    return [int(y) for y in find_peaks(d, height=3, distance=max(5, H // 60), prominence=4)[0]]


def _components(ink, top: int):
    import cv2

    n, _, st, cen = cv2.connectedComponentsWithStats(ink, 8)
    comps = []
    for i in range(1, n):
        x, y, w, h, area = st[i]
        if area >= MIN_AREA and cen[i][1] > top:
            comps.append({"x0": int(x), "y0": int(y), "x1": int(x + w), "y1": int(y + h), "cy": float(cen[i][1])})
    return comps


def _rows(comps, rules: list[int]) -> list[tuple[int, list[dict]]]:
    """[(line number on the page, strokes)]: the line number lets answers keep their position even
    if a row in between couldn't be read."""
    if len(rules) >= 5:
        edges = rules
        rows: dict[int, list[dict]] = {}
        for c in comps:
            k = int(np.searchsorted(edges, c["cy"]))       # gap index between rules
            rows.setdefault(k, []).append(c)
        return [(k, rows[k]) for k in sorted(rows)]
    # unruled: cluster by centre height
    if not comps:
        return []
    hmed = float(np.median([c["y1"] - c["y0"] for c in comps]))
    out: list[list[dict]] = []
    for c in sorted(comps, key=lambda c: c["cy"]):
        if out and c["cy"] - np.mean([o["cy"] for o in out[-1]]) < 0.6 * hmed:
            out[-1].append(c)
        else:
            out.append([c])
    return list(enumerate(out))


def _groups(row: list[dict], gap: float) -> list[dict]:
    out: list[dict] = []
    for c in sorted(row, key=lambda c: c["x0"]):
        if out and c["x0"] - out[-1]["x1"] <= gap:
            g = out[-1]
            g.update(x0=min(g["x0"], c["x0"]), x1=max(g["x1"], c["x1"]), y0=min(g["y0"], c["y0"]), y1=max(g["y1"], c["y1"]))
        else:
            out.append(dict(c))
    return out


def find_answers(bgr, header_bottom: float = 0.0) -> list[dict] | None:
    """Rows of the answer list: [{"number": box|None, "letter": box|None}] in px, or None if the page
    doesn't look like an answer list. `header_bottom` = page fraction above which is the header."""
    H, W = bgr.shape[:2]
    rules = _rules(bgr)
    spacing = float(np.median(np.diff(rules))) if len(rules) >= 5 else H / 30
    comps = [c for c in _components(_ink(bgr), int(header_bottom * H))
             if max(c["x1"] - c["x0"], c["y1"] - c["y0"]) >= 0.3 * spacing        # rule/margin specks
             and c["y1"] - c["y0"] >= 0.15 * spacing]                           # slivers of the blue rules
    rows = [(k, _groups(r, gap=max(8.0, 0.25 * spacing))) for k, r in _rows(comps, rules)]
    rows = [(k, g) for k, g in rows if g]
    narrow = [(k, g) for k, g in rows if max(x["x1"] for x in g) <= MAX_EXTENT * W]
    if len(narrow) < MIN_ROWS or len(narrow) < 0.6 * len(rows):
        return None                                       # wide rows = prose, not an answer list
    # The letter column: where the last group sits in rows that clearly have number + letter.
    pairs = [g[-1] for _, g in narrow if len(g) >= 2]
    if len(pairs) < MIN_ROWS:
        return None
    col = float(np.median([(x["x0"] + x["x1"]) / 2 for x in pairs]))
    tol = 0.06 * W
    out = []
    for k, g in narrow:
        letter = next((x for x in reversed(g) if abs((x["x0"] + x["x1"]) / 2 - col) <= tol), None)
        rest = [x for x in g if x is not letter and (x["x0"] + x["x1"]) / 2 < col - tol]
        num = ({k: f(x[k] for x in rest) for k, f in (("x0", min), ("y0", min), ("x1", max), ("y1", max))}
               if rest else None)
        if letter or num:
            out.append({"number": num, "letter": letter, "line": k})
    lettered = [i for i, r in enumerate(out) if r["letter"]]
    if len(lettered) < MIN_ROWS:
        return None
    out = out[lettered[0]:lettered[-1] + 1]               # number-only rows count only between answers
    first = out[0]["line"]
    for r in out:                                         # one answer per ruled line: Q = line offset + 1
        r["q"] = r["line"] - first + 1
    for r in out:                                         # a fused/missing number → a box left of the letter
        if r["number"] is None:
            L = r["letter"]
            w = int(1.2 * (L["x1"] - L["x0"]))
            r["number"] = {"x0": max(0, L["x0"] - 2 * w), "x1": max(1, L["x0"] - w // 2), "y0": L["y0"], "y1": L["y1"]}
    return out


@functools.lru_cache(maxsize=1)
def _prior(letters: str) -> np.ndarray:
    from PIL import Image

    return _score(Image.new("RGB", (64, 64), (235, 235, 230)), letters)


def _score(crop, letters: str) -> np.ndarray:
    """log P(letter | crop) for each allowed letter, teacher-forced through TrOCR."""
    import torch

    from app.ocr_local import _trocr

    proc, model, device = _trocr()
    pv = proc(images=[crop], return_tensors="pt").pixel_values.to(device)
    tok = proc.tokenizer(list(letters), return_tensors="pt", padding=True)
    ids, mask = tok.input_ids[:, 1:].to(device), tok.attention_mask[:, 1:].to(device)   # TrOCR emits no leading <s>
    start = torch.full((len(letters), 1), model.generation_config.decoder_start_token_id, device=device)
    with torch.no_grad():
        enc = model.encoder(pixel_values=pv).last_hidden_state.expand(len(letters), -1, -1)
        logits = model.decoder(input_ids=torch.cat([start, ids[:, :-1]], 1), encoder_hidden_states=enc).logits
    lp = torch.log_softmax(logits, -1).gather(2, ids.unsqueeze(-1)).squeeze(-1) * mask
    return lp.sum(1).cpu().numpy()


def read_letter(bgr, box: dict, letters: str = LETTERS) -> tuple[str, float]:
    import cv2
    from PIL import Image

    H, W = bgr.shape[:2]
    size = max(box["x1"] - box["x0"], box["y1"] - box["y0"])
    half = size // 2 + int(0.35 * size) + 4
    cx, cy = (box["x0"] + box["x1"]) // 2, (box["y0"] + box["y1"]) // 2
    crop = bgr[max(0, cy - half):min(H, cy + half), max(0, cx - half):min(W, cx + half)]
    s = _score(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)), letters) - _prior(letters)
    p = np.exp(s - s.max())
    p /= p.sum()
    return letters[int(p.argmax())], float(p.max())


def read_page(image_path: str, page: int, header_bottom: float, letters: str = LETTERS) -> list[Word] | None:
    """OCR words for an answer-list page (below the header), or None if it isn't one."""
    import cv2

    bgr = cv2.imread(image_path)
    rows = find_answers(bgr, header_bottom)
    if rows is None:
        return None
    H, W = bgr.shape[:2]

    def nb(b: dict) -> BBox:
        return (b["x0"] / W, b["y0"] / H, b["x1"] / W, b["y1"] / H)

    words: list[Word] = []
    for r in rows:
        n = r["q"]
        lid = f"{page}:mc:{n}"
        words.append({"index": 0, "page": page, "text": f"{n})", "bbox": nb(r["number"]),
                      "confidence": 0.95, "line_id": lid, "reader": "answer_list"})
        if r["letter"]:
            letter, conf = read_letter(bgr, r["letter"], letters)
            words.append({"index": 0, "page": page, "text": letter, "bbox": nb(r["letter"]),
                          "confidence": round(conf, 3), "line_id": lid, "reader": "answer_list"})
    return words
