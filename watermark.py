"""Find unwanted text watermarks (e.g. "DASTAN") in the fitted 1080x1920 frames with OCR (tesseract), so render.py can
remove them and place the captions right over them.

Needs `tesseract-ocr` (apt) and `pytesseract` (pip); without them the step is skipped. You can also give fixed boxes by
hand with the variable WATERMARK_BOXES, a JSON list of [x, y, w, h] as fractions of the frame, optionally with start / end
seconds, e.g. [[0.35, 0.47, 0.30, 0.05]] or [[0.35, 0.47, 0.30, 0.05, 6, 14]]."""
import difflib
import json
import os
import re

from utils import log

WORDS = [w.strip().upper() for w in os.getenv("WATERMARK_WORDS", "DASTAN").split(",") if w.strip()]
W, H = 1080, 1920


def _norm(s):
    return re.sub(r"[^A-Za-z]", "", s).upper()


LIGHT = (120, 150, 180, 210)      # light (white / semi-transparent) text: binarise at several brightness levels
DARK = (60, 100)                  # dark text


def _variants(gray):
    """Black-on-white images for OCR. A single contrast setting is not enough: a semi-transparent watermark only
    stands out at the right threshold (tested: one fixed threshold found it in 14/14 frames, auto-contrast in 0/14)."""
    for t in LIGHT:
        yield gray.point(lambda p, t=t: 0 if p > t else 255)
    for t in DARK:
        yield gray.point(lambda p, t=t: 0 if p < t else 255)


def _ocr(img):
    """[(x, y, w, h)] of the watermark words in one prepared image."""
    import pytesseract
    out = []
    for psm in ("11", "12"):
        d = pytesseract.image_to_data(img, lang="eng", config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
        for i, tok in enumerate(d["text"]):
            a = _norm(tok)
            if len(a) >= 4 and float(d["conf"][i]) >= 15 and any(difflib.SequenceMatcher(None, a, w).ratio() >= 0.72 for w in WORDS):
                out.append((d["left"][i], d["top"][i], d["width"][i], d["height"][i]))
        if out:
            break
    return out


def _hits(path):
    """Boxes of the watermark words in one full frame (stops at the first brightness level that finds them)."""
    from PIL import Image
    gray = Image.open(path).convert("L")
    for img in _variants(gray):
        found = _ocr(img)
        if found:
            return found
    return []


def _present(path, box, pad=40):
    """Is the watermark still at `box` in this frame? (OCR on a small enlarged crop: fast)"""
    from PIL import Image
    gray = Image.open(path).convert("L")
    x, y, w, h = box
    crop = gray.crop((max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)))
    crop = crop.resize((crop.width * 2, crop.height * 2), Image.Resampling.LANCZOS)
    return any(_ocr(img) for img in _variants(crop))


def _merge(boxes, gap=70):
    """Union of boxes that overlap or are close to each other."""
    out = []
    for b in boxes:
        for k, o in enumerate(out):
            if not (b[0] > o[0] + o[2] + gap or o[0] > b[0] + b[2] + gap or b[1] > o[1] + o[3] + gap or o[1] > b[1] + b[3] + gap):
                x0, y0 = min(b[0], o[0]), min(b[1], o[1])
                out[k] = (x0, y0, max(b[0] + b[2], o[0] + o[2]) - x0, max(b[1] + b[3], o[1] + o[3]) - y0)
                break
        else:
            out.append(tuple(b))
    return out


def find(frames):
    """frames: [(time_s, png_path)] sampled from the fitted video. Returns
    [{"box": (x, y, w, h), "start": s, "end": e}] in canvas pixels (padded, inside the frame)."""
    result = []
    raw = os.getenv("WATERMARK_BOXES", "").strip()
    if raw:
        try:
            for it in json.loads(raw):
                x, y, w, h = it[:4]
                result.append({"box": (int(x * W), int(y * H), int(w * W), int(h * H)),
                               "start": float(it[4]) if len(it) > 4 else 0.0, "end": float(it[5]) if len(it) > 5 else 1e9})
        except Exception as e:  # noqa: BLE001
            log.warning("WATERMARK_BOXES is not valid JSON (%s)", e)
    try:
        import pytesseract  # noqa: F401
    except Exception as e:  # noqa: BLE001
        log.warning("watermark search skipped (%s) - install tesseract-ocr and pytesseract", str(e)[:100])
        return result
    coarse = frames[::2][:30]                                          # step 1: find WHERE (every other frame)
    seen = [(t, _hits(p)) for t, p in coarse]
    boxes = _merge([b for _, hs in seen for b in hs])
    for box in boxes:
        n = sum(1 for _, hs in seen if any(abs(h[0] - box[0]) < box[2] + 90 and abs(h[1] - box[1]) < box[3] + 90 for h in hs))
        if n < min(2, len(coarse)):
            continue                                                   # a single accidental hit is not a watermark
        times = [t for t, p in frames if _present(p, box)]             # step 2: find WHEN (every frame, small crop)
        if not times:
            continue
        x, y, w, h = box
        px, py = max(14, int(w * 0.12)), max(12, int(h * 0.45))        # generous padding: the logo glow is wider than its text
        x0, y0 = max(2, x - px), max(2, y - py)
        x1, y1 = min(W - 2, x + w + px), min(H - 2, y + h + py)
        result.append({"box": (x0, y0, x1 - x0, y1 - y0), "start": max(0.0, min(times) - 0.6), "end": max(times) + 0.6})
        log.info("watermark found at x=%d y=%d w=%d h=%d during %.1f-%.1f s", x0, y0, x1 - x0, y1 - y0, min(times), max(times))
    if not result:
        log.info("no watermark words (%s) found", ", ".join(WORDS))
    return result
