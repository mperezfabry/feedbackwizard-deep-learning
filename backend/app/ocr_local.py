"""Local OCR for scanned, handwritten pages — nothing leaves the machine.

Two models, both downloaded once from Hugging Face / docTR's model store, then run offline on CPU/GPU:

  1. docTR (detection + a printed-text recognizer) finds every word box and groups words into lines.
     Printed text ("Name:", worksheet titles, typed questions) comes back with high confidence and
     is kept as-is.
  2. Lines docTR is NOT confident about are handwriting → the line is cropped from the page image
     and read by TrOCR (`microsoft/trocr-base-handwritten`), which reads whole lines (context helps).
     The line's text is then laid back onto docTR's word boxes:
       - same number of words as boxes → 1:1,
       - otherwise the line's horizontal span is divided in proportion to word lengths.

Confidence for a TrOCR line = mean token probability of the greedy decode.

Before any of that, `upright()` turns sideways / upside-down pages the right way up (phone photos
can arrive sideways when a browser drops the EXIF rotation flag; scans can be fed in upside down):
a reduced copy is read in each orientation and the one that reads clearly best wins.
"""

from __future__ import annotations

import functools
import re
from pathlib import Path

from app import answer_sheet
from app.config import settings
from app.state import BBox, PageInfo, Word

PRINTED_CONF = 0.90      # docTR line confidence at/above which we trust its (printed-text) reading
PAD = 0.004              # normalized padding around a line crop
BATCH = 8                # TrOCR lines per batch on CPU
GPU_BATCH = 48           # …and on a GPU (TrOCR-base in fp32 uses ~2 GB at this size)


def _gpu() -> bool:
    import torch

    return torch.cuda.is_available()


@functools.lru_cache(maxsize=1)
def _doctr():
    from doctr.models import ocr_predictor

    pred = ocr_predictor(pretrained=True, assume_straight_pages=True)
    return pred.cuda() if _gpu() else pred


ORIENT_SIDE = 1100        # px, long side of the reduced copy used to test orientations
ORIENT_MIN_WORDS = 15    # fewer words than this both ways up → the text probably runs sideways
ORIENT_MARGIN = 1.25     # another orientation must read this much better before we turn the page
ORIENT_MIN_SCORE = 10.0  # …and read at least this much text (blank pages are never turned)


def _read_score(img) -> tuple[int, float]:
    """(words found, sum of docTR word confidences) for words of 2+ characters."""
    import numpy as np

    doc = _doctr()([np.array(img)])
    conf = [w.confidence for b in doc.pages[0].blocks for l in b.lines for w in l.words if len(w.value) >= 2]
    return len(conf), float(sum(conf))


def detect_rotation(img) -> int:
    """Degrees counter-clockwise the page content is turned (0/90/180/270); rotate by -that to fix.

    Reads a reduced copy in each candidate orientation and keeps the one that reads best: docTR's
    detector barely finds words in sideways text, and its recognizer is far less confident on
    upside-down text, so "how much confident text comes out" is a strong signal. (docTR's
    page-orientation classifier was tried first and dropped: it mixes up 90 and 270 degrees.)
    Usually 2 reads (upright, upside down); 4 when neither finds text (sideways or blank)."""
    small = img.copy()
    small.thumbnail((ORIENT_SIDE, ORIENT_SIDE))
    scores = {0: _read_score(small), 180: _read_score(small.rotate(180))}
    if max(n for n, _ in scores.values()) < ORIENT_MIN_WORDS:
        for k in (90, 270):
            scores[k] = _read_score(small.rotate(k, expand=True))
    # rotating the copy by k CCW made it readable → the content is turned (360 - k) CCW
    best_k, (_, best) = max(scores.items(), key=lambda kv: kv[1][1])
    if best_k == 0 or best < ORIENT_MIN_SCORE or best < ORIENT_MARGIN * scores[0][1]:
        return 0
    return (360 - best_k) % 360


def apply_rotation(info: PageInfo, tilt: int) -> None:
    """Turn a rendered page image upright in place (tilt = degrees CCW the content is turned)."""
    if not tilt:
        return
    from PIL import Image

    img = Image.open(info["image_path"]).convert("RGB").rotate(-tilt, expand=True)
    img.save(info["image_path"])
    info["width_px"], info["height_px"] = img.size


def upright(info: PageInfo) -> int:
    """Rotate a rendered page image in place if it's sideways/upside down; returns the fix applied."""
    from PIL import Image

    tilt = detect_rotation(Image.open(info["image_path"]).convert("RGB"))
    apply_rotation(info, tilt)
    return tilt


def read_page(info: PageInfo) -> dict:
    """Everything the GPU worker does for one page: {"tilt", "words", "handwritten_lines", "device"}."""
    tilt = upright(info)
    stats: dict = {}
    words = ocr_pages([info], on_page=lambda p, n, hand: stats.update(hand=hand))
    return {"tilt": tilt, "words": words, "handwritten_lines": stats.get("hand", 0),
            "device": "cuda" if _gpu() else "cpu"}


@functools.lru_cache(maxsize=1)
def _trocr():
    import torch
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    proc = TrOCRProcessor.from_pretrained(settings.handwriting_model)
    model = VisionEncoderDecoderModel.from_pretrained(settings.handwriting_model).eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return proc, model.to(device), device


def read_handwritten_lines(crops: list, model=None) -> list[tuple[str, float]]:
    """TrOCR on PIL line crops → [(text, confidence)]. `model` = (processor, model, device) to read
    with a student's personal handwriting model (app/handwriting.py) instead of the generic one."""
    import torch

    proc, model, device = model or _trocr()
    out: list[tuple[str, float]] = []
    step = GPU_BATCH if device == "cuda" else BATCH
    for i in range(0, len(crops), step):
        batch = crops[i : i + step]
        pixels = proc(images=batch, return_tensors="pt").pixel_values.to(device)
        with torch.inference_mode():
            gen = model.generate(pixels, max_new_tokens=64, num_beams=1, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True)
            logp = model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True)
        texts = proc.batch_decode(gen.sequences, skip_special_tokens=True)
        pad_id = model.generation_config.pad_token_id
        for t, seq, lp in zip(texts, gen.sequences[:, 1:], logp):
            keep = seq != pad_id
            conf = float(lp[keep].exp().mean()) if keep.any() else 0.0
            t = re.sub(r"\s+([,.;:!?)])", r"\1", " ".join(t.split()))   # TrOCR spaces out punctuation
            out.append((t, conf))
    return out


def split_line(text: str, boxes: list[BBox], line: BBox) -> list[tuple[str, BBox]]:
    """Lay a line's words onto its detected word boxes (1:1 if counts match, else proportional)."""
    tokens = text.split()
    if not tokens:
        return []
    if len(tokens) == len(boxes):
        return list(zip(tokens, boxes))
    x0, y0, x1, y1 = line
    total = sum(len(t) + 1 for t in tokens) - 1
    out, cur = [], 0
    for t in tokens:
        a = x0 + (x1 - x0) * cur / total
        cur += len(t)
        b = x0 + (x1 - x0) * cur / total
        cur += 1
        out.append((t, (a, y0, b, y1)))
    return out


def _bbox(geom) -> BBox:
    (a, b), (c, d) = geom
    return (float(a), float(b), float(c), float(d))


def ocr_pages(pages: list[PageInfo], on_page=None) -> list[Word]:
    """OCR rendered page images. `on_page(page_index, n_words, n_handwritten_lines)` reports progress."""
    from doctr.io import DocumentFile
    from PIL import Image

    words: list[Word] = []
    for info in pages:
        p = info["page_index"]
        doc = _doctr()(DocumentFile.from_images([info["image_path"]]))
        img = Image.open(info["image_path"]).convert("RGB")
        W, H = img.size

        lines = []                                     # (line_id, line bbox, [docTR words], conf)
        for b, block in enumerate(doc.pages[0].blocks):
            for l, line in enumerate(block.lines):
                if not line.words:
                    continue
                conf = sum(w.confidence for w in line.words) / len(line.words)
                lines.append((f"{p}:{b}:{l}", _bbox(line.geometry), line.words, conf))
        lines.sort(key=lambda x: (round(x[1][1], 2), x[1][0]))

        # Handwritten "1) A / 2) C" answer list? Read it with the dedicated reader (app/answer_sheet.py)
        # and keep general OCR only for the Name/Period/Date header above it.
        header_bottom = max((lb[3] for _, lb, dw, _ in lines if lb[1] < 0.4
                             and any(sum(ch.isalpha() for ch in w.value) >= 3 for w in dw)), default=0.0)
        answers = answer_sheet.read_page(info["image_path"], p, header_bottom)
        if answers:
            lines = [ln for ln in lines if ln[1][3] <= header_bottom + 0.005]

        hand = [i for i, (_, _, _, c) in enumerate(lines) if c < PRINTED_CONF]
        crops = []
        for i in hand:
            x0, y0, x1, y1 = lines[i][1]
            crops.append(img.crop((int(max(0, x0 - PAD) * W), int(max(0, y0 - PAD) * H),
                                   int(min(1, x1 + PAD) * W), int(min(1, y1 + PAD) * H))))
        readings = dict(zip(hand, read_handwritten_lines(crops))) if crops else {}

        for i, (line_id, lbox, dwords, conf) in enumerate(lines):
            if i in readings:
                text, tconf = readings[i]
                pieces = split_line(text, sorted((_bbox(w.geometry) for w in dwords), key=lambda bb: bb[0]), lbox)
                for t, bb in pieces:
                    words.append({"index": len(words), "page": p, "text": t, "bbox": bb,
                                  "confidence": round(tconf, 3), "line_id": line_id, "reader": "trocr"})
            else:
                for w in dwords:
                    words.append({"index": len(words), "page": p, "text": w.value, "bbox": _bbox(w.geometry),
                                  "confidence": round(float(w.confidence), 3), "line_id": line_id, "reader": "doctr"})
        if answers:
            for w in answers:
                w["index"] = len(words)
                words.append(w)
        if on_page:
            on_page(p, sum(1 for w in words if w["page"] == p), len(hand))
    return words


def warm_up() -> None:
    """Download/load the models (call before a demo so the first paper isn't slow)."""
    _doctr()
    _trocr()


if __name__ == "__main__":  # python -m app.ocr_local page.png
    import sys

    imgs = [{"page_index": i, "image_path": str(Path(a))} for i, a in enumerate(sys.argv[1:])]
    for w in ocr_pages(imgs):  # type: ignore[arg-type]
        print(f'{w["page"]} {w["confidence"]:.2f} {w["line_id"]:>8} {w["text"]}')
