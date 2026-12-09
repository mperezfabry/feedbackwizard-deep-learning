"""Phone photos → a clean, page-per-photo PDF (what ingest_and_ocr expects).

For each photo:
  1. Apply the EXIF rotation (phones store portrait shots sideways + a rotation flag).
  2. Find the sheet of paper: largest 4-corner contour covering ≥ 25% of the frame.
  3. If found, warp it flat to a Letter-shaped rectangle (perspective correction).
     If not (paper fills the frame, busy desk), keep the whole photo.
  4. Place it on a Letter-size PDF page.

Deterministic OpenCV only; nothing leaves the machine.
"""

from __future__ import annotations

import io
from pathlib import Path

LETTER = (612, 792)          # points
OUT_LONG = 2200              # px on the long side after warping (~200 dpi on Letter)


def _load(data: bytes):
    import numpy as np
    from PIL import Image, ImageOps

    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert("RGB")
    return np.array(img)[:, :, ::-1].copy()    # → BGR for OpenCV


def _order(pts):
    import numpy as np

    pts = pts.reshape(4, 2).astype("float32")
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], dtype="float32")  # tl tr br bl


def find_page(bgr):
    """4 corners of the paper, or None."""
    import cv2

    h, w = bgr.shape[:2]
    scale = 1000 / max(h, w)
    small = cv2.resize(bgr, (int(w * scale), int(h * scale)))
    gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.dilate(cv2.Canny(gray, 50, 150), None, iterations=2)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    area_min = 0.25 * small.shape[0] * small.shape[1]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:8]:
        if cv2.contourArea(c) < area_min:
            break
        approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return _order(approx) / scale
    return None


def flatten(bgr):
    import cv2
    import numpy as np

    quad = find_page(bgr)
    portrait = bgr.shape[0] >= bgr.shape[1]
    if quad is None:
        return bgr, False
    tl, tr, br, bl = quad
    wid = max(np.linalg.norm(tr - tl), np.linalg.norm(br - bl))
    hei = max(np.linalg.norm(bl - tl), np.linalg.norm(br - tr))
    portrait = hei >= wid
    W, H = (int(OUT_LONG * 8.5 / 11), OUT_LONG) if portrait else (OUT_LONG, int(OUT_LONG * 8.5 / 11))
    M = cv2.getPerspectiveTransform(quad, np.array([[0, 0], [W, 0], [W, H], [0, H]], dtype="float32"))
    return cv2.warpPerspective(bgr, M, (W, H), flags=cv2.INTER_CUBIC), True


def images_to_pdf(images: list[bytes], out_path: Path) -> dict:
    """Returns {"pages": n, "flattened": k} — k photos had their page edges found and straightened."""
    import cv2
    import pymupdf

    doc = pymupdf.open()
    flattened = 0
    for data in images:
        bgr, ok = flatten(_load(data))
        flattened += ok
        h, w = bgr.shape[:2]
        if max(h, w) > OUT_LONG:                       # cap size of un-warped photos too
            s = OUT_LONG / max(h, w)
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
            h, w = bgr.shape[:2]
        pw, ph = LETTER if h >= w else LETTER[::-1]
        page = doc.new_page(width=pw, height=ph)
        jpg = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes()
        page.insert_image(page.rect, stream=jpg, keep_proportion=True)
    doc.save(out_path, garbage=4, deflate=True)
    doc.close()
    return {"pages": len(images), "flattened": flattened}
