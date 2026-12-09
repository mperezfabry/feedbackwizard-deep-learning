"""Personal handwriting models: fine-tune TrOCR to one student's handwriting (LoRA adapters).

The idea: on the first day, every student hand-writes the same short script (SCRIPT below). Since
the text is known, each written line is a labelled training example. A small LoRA adapter (a few
million extra weights, ~28 MB) is trained on top of the shared TrOCR model for that student, so 150
students = 1 base model (1.3 GB) + 150 adapters, not 150 copies of the model.

When a paper is graded, the first pass (generic OCR) finds the student; if that student has a
handwriting model, their handwritten lines are re-read with it (nodes/personal_ocr.py).

Training a model from a scanned sample (`train()`):
  1. LINES. docTR finds the text lines on each sample page (same detector as normal OCR); each line
     is cropped and given a rough first reading by the generic TrOCR.
  2. ALIGN. All rough readings are concatenated and aligned to the script character by character
     (difflib); each line's span of the reading maps to a span of the script, snapped to whole words.
     Robust to a student wrapping lines differently, skipping a line, or writing a header: lines that
     match the script poorly (< MIN_MATCH of their characters) are dropped.
  3. DATA. Every aligned line is a (crop, text) pair. Lines whose docTR word count equals the
     target's also yield crops of random 2-4-word sub-spans (more, shorter examples). Every 6th line
     is held out for validation. Training crops are randomly augmented (small rotation/shear/scale,
     brightness/contrast, blur) so the model learns the hand, not the exact pixels.
  4. TRAIN. LoRA (rank R on the attention + feed-forward projections of the encoder and decoder)
     with teacher forcing: cross-entropy of the target tokens. AdamW, linear warm-up then cosine
     decay, bf16 autocast on GPU, gradient clipping. After every epoch: loss, character error rate
     (CER) and confidence on the held-out lines; the epoch with the lowest held-out loss is kept;
     stop after PATIENCE epochs without improvement.
  5. SAVE. The adapter + meta.json (CER and mean confidence before/after, sizes, hyperparameters).

Storage: <COURSE_DIR>/handwriting/<student_id>/
    sample/0.png …         the scanned sample pages
    models/<version>/      adapter_model.safetensors, adapter_config.json
    model.json             {"version", "trained", "metrics", "hyperparameters"} of the current model
"""

from __future__ import annotations

import difflib
import functools
import json
import random
import re
import time
from pathlib import Path

from app.config import settings

SCRIPT_VERSION = 1
# One line of the script per ruled line. Pangrams cover every letter; then capitals, digits,
# punctuation and contractions; plain sentences with common essay words; and a line of misspellings
# written AS SHOWN, which teaches the model to copy what's on the page instead of "correcting" it.
SCRIPT = [
    "The quick brown fox jumps over the lazy dog.",
    "Sphinx of black quartz, judge my vow.",
    "How vexingly quick daft zebras jump!",
    "The five boxing wizards jump quickly.",
    "Jackdaws love my big sphinx of quartz.",
    "Bright vixens jump; dozy fowl quack.",
    "A B C D E F G H I J K L M",
    "N O P Q R S T U V W X Y Z",
    "0 1 2 3 4 5 6 7 8 9 10 25 100",
    "In 1950, 2003 and 2026 (not 1899).",
    "People in every country want a fair government.",
    "However, the leaders could not agree on a plan.",
    "Both sides thought they would win quickly.",
    "It wasn't easy, and they didn't give up.",
    "Which group was right? Nobody really knows!",
    "First, they argued; then, they fought.",
    "Through the winter, families moved south and north.",
    "The treaty was important because it ended the fighting.",
    "Some soldiers were brave, others were afraid.",
    "Jessica, Kevin, Maria and Zack visited Quebec.",
    'My teacher said: "Write clearly and check your work."',
    "Although it rained, the twelve students walked home.",
    "Exactly sixty-seven jars of jam were sold.",
    "Look, listen, and learn something new every day.",
    "Spell these as shown: becuz, wuz, thier, recieve.",
    "alot, definately, untill, writting, beleive.",
    "The end of the sample. Thank you!",
]

# hyperparameters (chosen for ~25 lines of data on an 8 GB laptop GPU; see docs/MODELS.md)
R, ALPHA, DROPOUT = 16, 32, 0.05
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "out_proj", "fc1", "fc2"]
LR, BATCH, MAX_EPOCHS, PATIENCE, WARMUP = 4e-4, 8, 30, 5, 0.1
SUBSPANS_PER_LINE = 3
VAL_EVERY = 6            # every 6th aligned line is held out
MIN_MATCH = 0.45         # a sample line must match the script this well to be used
PAD = 0.004              # crop padding (page fraction), same as normal OCR


# --------------------------------------------------------------------------- #
# storage
# --------------------------------------------------------------------------- #
def student_dir(sid: str, course_dir: str | Path | None = None) -> Path:
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", sid)
    return Path(course_dir or settings.course_dir) / "handwriting" / safe


def model_info(sid: str, course_dir=None) -> dict | None:
    p = student_dir(sid, course_dir) / "model.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None


def adapter_path(sid: str, version: str, course_dir=None) -> Path:
    return student_dir(sid, course_dir) / "models" / version


def all_models(course_dir=None) -> dict[str, dict]:
    root = Path(course_dir or settings.course_dir) / "handwriting"
    out = {}
    if root.is_dir():
        for d in root.iterdir():
            info = model_info(d.name, course_dir) if (d / "model.json").exists() else None
            if info:
                out[info.get("student_id", d.name)] = info
    return out


# --------------------------------------------------------------------------- #
# 1-3: sample → aligned (crop, text) pairs
# --------------------------------------------------------------------------- #
def _line_crops(image_path: str):
    """docTR lines on a page → [(crop, [word crops], text-box geometry)] in reading order."""
    from doctr.io import DocumentFile
    from PIL import Image

    from app.ocr_local import _bbox, _doctr

    doc = _doctr()(DocumentFile.from_images([image_path]))
    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    lines = []
    for block in doc.pages[0].blocks:
        for line in block.lines:
            if line.words:
                lines.append((_bbox(line.geometry), sorted((_bbox(w.geometry) for w in line.words), key=lambda b: b[0])))
    lines.sort(key=lambda x: (round(x[0][1], 2), x[0][0]))

    def crop(b):
        x0, y0, x1, y1 = b
        return img.crop((int(max(0, x0 - PAD) * W), int(max(0, y0 - PAD) * H),
                         int(min(1, x1 + PAD) * W), int(min(1, y1 + PAD) * H)))

    return [(crop(lb), [crop(wb) for wb in wbs]) for lb, wbs in lines]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


def align(readings: list[str], script: list[str] = SCRIPT) -> list[tuple[str, float]]:
    """For each rough line reading: (the script text it most likely shows, match quality 0..1).

    Character-level alignment of the whole sample against the whole script, so one misread word
    doesn't throw off a line, and lines may wrap differently from the script."""
    target = " ".join(script)
    tnorm = target.lower()
    joined, spans = "", []
    for r in readings:
        a = len(joined)
        joined += _norm(r) + " "
        spans.append((a, len(joined) - 1))
    sm = difflib.SequenceMatcher(None, joined, tnorm, autojunk=False)
    mapping: dict[int, int] = {}           # reading char → script char, for matched characters
    for i, j, n in sm.get_matching_blocks():
        for k in range(n):
            mapping[i + k] = j + k
    out = []
    for a, b in spans:
        hits = [mapping[i] for i in range(a, b) if i in mapping and joined[i] != " "]
        letters = sum(1 for i in range(a, b) if joined[i] != " ")
        if not hits or not letters:
            out.append(("", 0.0))
            continue
        s, e = min(hits), max(hits) + 1
        while s > 0 and target[s - 1] != " ":             # snap to whole words
            s -= 1
        while e < len(target) and target[e] != " ":
            e += 1
        text = target[s:e].strip()
        out.append((text, len(hits) / max(letters, len(text.replace(" ", "")))))
    return out


def build_dataset(image_paths: list[str], log=print, seed: int = 0) -> dict:
    """Sample pages → {"train": [(img, text)], "val": [(img, text)], "lines": n, "dropped": n}."""
    from app.ocr_local import read_handwritten_lines

    lines = [ln for p in image_paths for ln in _line_crops(p)]
    log(f"found {len(lines)} text lines on {len(image_paths)} page(s); reading them roughly to line them up with the script")
    readings = [t for t, _ in read_handwritten_lines([c for c, _ in lines])]
    aligned = align(readings)
    rng = random.Random(seed)
    train, val, used, dropped = [], [], 0, 0
    for (crop, words), (text, q) in zip(lines, aligned):
        if q < MIN_MATCH or len(text) < 2:
            dropped += 1
            continue
        used += 1
        if used % VAL_EVERY == 0:
            val.append((crop, text))
            continue
        train.append((crop, text))
        toks = text.split()
        if len(words) == len(toks) and len(toks) >= 3:      # word boxes line up 1:1 → sub-span crops
            for _ in range(SUBSPANS_PER_LINE):
                n = rng.randint(2, min(4, len(toks) - 1))
                i = rng.randint(0, len(toks) - n)
                train.append((_hstack(words[i:i + n]), " ".join(toks[i:i + n])))
    log(f"{used} lines matched the script ({dropped} skipped: header, blank or unreadable); "
        f"{len(train)} training examples, {len(val)} held-out lines")
    return {"train": train, "val": val, "lines": used, "dropped": dropped}


def _hstack(crops):
    from PIL import Image

    h = max(c.height for c in crops)
    gap = max(6, h // 4)
    out = Image.new("RGB", (sum(c.width for c in crops) + gap * (len(crops) - 1), h), (255, 255, 255))
    x = 0
    for c in crops:
        out.paste(c, (x, (h - c.height) // 2))
        x += c.width + gap
    return out


def _augment():
    from torchvision import transforms as T

    return T.Compose([
        T.RandomApply([T.RandomAffine(degrees=2.5, translate=(0.02, 0.06), scale=(0.9, 1.08), shear=6,
                                      fill=(255, 255, 255))], p=0.8),
        T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.35)], p=0.7),
        T.RandomApply([T.GaussianBlur(3, sigma=(0.1, 1.0))], p=0.25),
    ])


# --------------------------------------------------------------------------- #
# 4: LoRA fine-tuning
# --------------------------------------------------------------------------- #
def _base_model():
    """A fresh base TrOCR (separate from the shared reader, which must stay untouched)."""
    import torch
    from transformers import VisionEncoderDecoderModel

    from app.ocr_local import _trocr

    proc, _, device = _trocr()
    model = VisionEncoderDecoderModel.from_pretrained(settings.handwriting_model)
    return proc, model.to(device), device, torch


def as_target(text: str) -> str:
    """TrOCR was trained on IAM-style text with a space before punctuation ("quartz , judge"); match
    it so fine-tuning only has to learn the handwriting. The reader joins it back afterwards."""
    return re.sub(r"\s*([,.;:!?)\"])", r" \1", text).strip()


def target_ids(proc, texts, device):
    """Token ids the decoder should produce: no leading <s> (TrOCR goes straight from the decoder
    start token to the first word), ending in </s>; plus the padding mask."""
    tok = proc.tokenizer([as_target(t) for t in texts], return_tensors="pt", padding=True)
    return tok.input_ids[:, 1:].to(device), tok.attention_mask[:, 1:].to(device)


def _loss(model, proc, images, texts, device, torch):
    pv = proc(images=images, return_tensors="pt").pixel_values.to(device)
    ids, mask = target_ids(proc, texts, device)
    start = torch.full((len(texts), 1), model.generation_config.decoder_start_token_id, device=device)
    dec = torch.cat([start, ids[:, :-1]], 1)
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
        logits = model(pixel_values=pv, decoder_input_ids=dec).logits
    lp = torch.nn.functional.cross_entropy(logits.float().transpose(1, 2), ids, reduction="none")
    return (lp * mask).sum() / mask.sum()


def evaluate(model, proc, device, val: list, torch) -> dict:
    """Character error rate + mean token confidence of greedy readings of the held-out lines."""
    from rapidfuzz.distance import Levenshtein

    if not val:
        return {"cer": None, "confidence": None, "loss": None, "examples": []}
    model.eval()
    texts, confs, losses = [], [], []
    with torch.no_grad():
        for i in range(0, len(val), 16):
            chunk = val[i:i + 16]
            losses.append(float(_loss(model, proc, [im for im, _ in chunk], [t for _, t in chunk], device, torch)) * len(chunk))
    with torch.inference_mode():
        for i in range(0, len(val), 16):
            pv = proc(images=[im for im, _ in val[i:i + 16]], return_tensors="pt").pixel_values.to(device)
            gen = model.generate(pixel_values=pv, max_new_tokens=64, num_beams=1, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True)
            texts += proc.batch_decode(gen.sequences, skip_special_tokens=True)
            sc = model.compute_transition_scores(gen.sequences, gen.scores, normalize_logits=True).exp()
            for row in sc:
                row = row[row > 0]
                confs.append(float(row.mean()) if len(row) else 0.0)
    texts = [re.sub(r"\s+([,.;:!?)\"])", r"\1", " ".join(p.split())) for p in texts]   # as the reader does
    errs = sum(Levenshtein.distance(p.strip(), t) for p, (_, t) in zip(texts, val))
    chars = sum(len(t) for _, t in val)
    return {"cer": round(errs / max(chars, 1), 4), "confidence": round(sum(confs) / len(confs), 3),
            "loss": round(sum(losses) / len(val), 4),
            "examples": [{"truth": t, "read": p.strip()} for p, (_, t) in list(zip(texts, val))[:6]]}


def train(sid: str, image_paths: list[str], out_dir: Path, log=print, seed: int = 0) -> dict:
    """Train one student's adapter from their sample pages; returns metrics (also in out_dir/meta.json)."""
    from peft import LoraConfig, get_peft_model

    t0 = time.time()
    random.seed(seed)
    data = build_dataset(image_paths, log=log, seed=seed)
    if len(data["train"]) < 8:
        raise ValueError(f"only {len(data['train'])} usable training examples — is this the handwriting script, "
                         "one script line per ruled line?")
    proc, model, device, torch = _base_model()
    torch.manual_seed(seed)

    before = evaluate(model, proc, device, data["val"], torch)
    log(f"before training (generic model): held-out CER {before['cer']}, loss {before['loss']}, "
        f"confidence {before['confidence']}")

    cfg = LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=DROPOUT, target_modules=TARGETS, bias="none")
    model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    log(f"LoRA r={R}: training {trainable / 1e6:.1f}M of {total / 1e6:.0f}M weights ({100 * trainable / total:.1f}%)")

    aug = _augment()
    train_set = data["train"]
    steps_per_epoch = (len(train_set) + BATCH - 1) // BATCH
    total_steps = steps_per_epoch * MAX_EPOCHS
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.01)
    warm = max(1, int(WARMUP * total_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + __import__("math").cos(
            __import__("math").pi * (s - warm) / max(1, total_steps - warm))))

    # Model selection on held-out LOSS (smooth; CER on a handful of lines hits 0 and stops moving);
    # CER is what's reported.
    best = {"loss": before["loss"] if before["loss"] is not None else 1e9, "cer": before["cer"], "epoch": 0}
    best_state, history, bad = None, [], 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        random.shuffle(train_set)
        losses = []
        for i in range(0, len(train_set), BATCH):
            batch = train_set[i:i + BATCH]
            loss = _loss(model, proc, [aug(im) for im, _ in batch], [t for _, t in batch], device, torch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            losses.append(float(loss.detach()))
        ev = evaluate(model, proc, device, data["val"], torch)
        history.append({"epoch": epoch, "loss": round(sum(losses) / len(losses), 4), "val_loss": ev["loss"],
                        "val_cer": ev["cer"], "val_confidence": ev["confidence"]})
        log(f"epoch {epoch}: train loss {history[-1]['loss']}, held-out loss {ev['loss']}, CER {ev['cer']}, "
            f"confidence {ev['confidence']}")
        if ev["loss"] is not None and ev["loss"] < best["loss"] - 1e-4:
            best, bad = {"loss": ev["loss"], "cer": ev["cer"], "epoch": epoch, "confidence": ev["confidence"],
                         "examples": ev["examples"]}, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}
        else:
            bad += 1
            if bad >= PATIENCE:
                log(f"no improvement for {PATIENCE} epochs — stopping")
                break
        if not data["val"] and epoch >= 12:          # nothing held out: fixed schedule
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}
            break

    if best_state is None:                           # never beat the generic model: keep the last epoch
        best_state = {k: v.detach().clone() for k, v in model.state_dict().items() if "lora_" in k}
        best = {**best, "epoch": epoch}
    model.load_state_dict(best_state, strict=False)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    metrics = {
        "student_id": sid, "script_version": SCRIPT_VERSION,
        "lines_used": data["lines"], "lines_skipped": data["dropped"],
        "train_examples": len(data["train"]), "val_lines": len(data["val"]),
        "before": {"cer": before["cer"], "loss": before["loss"], "confidence": before["confidence"]},
        "after": {"cer": best.get("cer"), "loss": best.get("loss"), "confidence": best.get("confidence")},
        "best_epoch": best["epoch"], "epochs_run": len(history), "history": history,
        "examples_before": before["examples"], "examples_after": best.get("examples", []),
        "seconds": round(time.time() - t0, 1), "device": device,
        "hyperparameters": {"lora_r": R, "lora_alpha": ALPHA, "dropout": DROPOUT, "targets": TARGETS, "lr": LR,
                            "batch": BATCH, "max_epochs": MAX_EPOCHS, "patience": PATIENCE, "warmup": WARMUP,
                            "subspans_per_line": SUBSPANS_PER_LINE, "trainable_weights": trainable},
    }
    (out_dir / "meta.json").write_text(json.dumps(metrics, indent=1), encoding="utf-8")
    log(f"done in {metrics['seconds']} s — held-out CER {before['cer']} → {best.get('cer')} "
        f"(best epoch {best['epoch']})")
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return metrics


# --------------------------------------------------------------------------- #
# using a student's model
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=1)
def _personal_base():
    """One extra TrOCR copy that student adapters are loaded into (and switched between)."""
    from peft import PeftModel

    proc, model, device, torch = _base_model()
    return {"proc": proc, "device": device, "peft": None, "loaded": set(), "PeftModel": PeftModel, "base": model}


def personal_model(sid: str, version: str, path: Path):
    """(processor, model with this student's adapter active, device)."""
    st = _personal_base()
    name = re.sub(r"[^A-Za-z0-9_]", "_", f"{sid}_{version}")
    if st["peft"] is None:
        st["peft"] = st["PeftModel"].from_pretrained(st["base"], str(path), adapter_name=name).eval()
        st["loaded"].add(name)
    elif name not in st["loaded"]:
        st["peft"].load_adapter(str(path), adapter_name=name)
        st["loaded"].add(name)
    st["peft"].set_adapter(name)
    return st["proc"], st["peft"], st["device"]


def read_lines_personal(image_path: str, lines: list[dict], sid: str, version: str, path: Path) -> dict:
    """Re-read handwritten lines of a page with a student's model.
    lines: [{"line_id", "bbox": line box, "boxes": [word boxes]}] → {line_id: {"words": [(text, box)], "confidence"}}"""
    from PIL import Image

    from app.ocr_local import read_handwritten_lines, split_line

    img = Image.open(image_path).convert("RGB")
    W, H = img.size
    crops = []
    for ln in lines:
        x0, y0, x1, y1 = ln["bbox"]
        crops.append(img.crop((int(max(0, x0 - PAD) * W), int(max(0, y0 - PAD) * H),
                               int(min(1, x1 + PAD) * W), int(min(1, y1 + PAD) * H))))
    model = personal_model(sid, version, path)
    out = {}
    for ln, (text, conf) in zip(lines, read_handwritten_lines(crops, model=model)):
        boxes = [tuple(b) for b in ln["boxes"]]
        out[ln["line_id"]] = {"words": [(t, list(b)) for t, b in split_line(text, boxes, tuple(ln["bbox"]))],
                              "confidence": round(conf, 3)}
    return out
