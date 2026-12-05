"""Find unwanted text watermarks (e.g. "DASTAN") in the fitted 1080x1920 frames with OCR (tesseract), so render.py can
remove them and place the captions right over them.

The friend's DASTAN mark is faint (semi-transparent, ~125 px wide) and normally sits in the lower middle of the picture,
sometimes a bit higher or lower. It is searched with a local-contrast filter in that zone (WATERMARK_ZONE = x,y,w,h as
fractions, default 0.25,0.58,0.50,0.30) and, as a second chance, over the whole frame.

Needs `tesseract-ocr` (apt) and `pytesseract` (pip); without them the step is skipped. You can also give fixed boxes by
hand with the variable WATERMARK_BOXES, a JSON list of [x, y, w, h] as fractions of the frame, optionally with start / end
seconds, e.g. [[0.35, 0.47, 0.30, 0.05]] or [[0.35, 0.47, 0.30, 0.05, 6, 14]]."""
import difflib
import json
import os
import re

from utils import log

os.environ.setdefault("OMP_THREAD_LIMIT", "1")       # one thread per tesseract process (two run side by side)

WORDS = [w.strip().upper() for w in os.getenv("WATERMARK_WORDS", "DASTAN").split(",") if w.strip()]
W, H = 1080, 1920
try:
    ZONE = [float(v) for v in os.getenv("WATERMARK_ZONE", "0.25,0.58,0.50,0.30").split(",")][:4]
except ValueError:
    ZONE = [0.25, 0.58, 0.50, 0.30]


def _norm(s):
    return re.sub(r"[^A-Za-z]", "", s).upper()


LIGHT = (120, 150, 180, 210)      # light text: binarise the whole frame at several brightness levels
DARK = (60, 100)                  # dark text


def _local_variants(gray):
    """Black-on-white images in which only what is lighter (or darker) than its own surroundings is kept. This is what
    finds a faint, semi-transparent mark over a busy background (tested on the real DASTAN frame: it is found with the
    +10 setting while global thresholds find nothing)."""
    import numpy as np
    from PIL import Image, ImageFilter
    a = np.asarray(gray).astype(np.float32)
    d = a - np.asarray(gray.filter(ImageFilter.GaussianBlur(6))).astype(np.float32)
    for mask in (d > 10, d > 6, d < -10):
        yield Image.fromarray(np.where(mask, 0, 255).astype(np.uint8))


def _global_variants(gray):
    for t in LIGHT:
        yield gray.point(lambda p, t=t: 0 if p > t else 255)
    for t in DARK:
        yield gray.point(lambda p, t=t: 0 if p < t else 255)


def _accept(tok, conf):
    """A recognised token counts as the watermark word: a (nearly) full word, or a clear piece of it."""
    a = _norm(tok)
    if len(a) < 4 or conf < 40:
        return False
    for wd in WORDS:
        if difflib.SequenceMatcher(None, a, wd).ratio() >= 0.8 or (len(a) >= 4 and a in wd and conf >= 45):
            return True
    return False


def _ocr(img, scale=1.0, psms=("11", "12")):
    """[(x, y, w, h)] (in the coordinates of the image before up-scaling) of the watermark word in one prepared image."""
    import pytesseract
    out = []
    for psm in psms:
        d = pytesseract.image_to_data(img, lang="eng", config=f"--psm {psm}", output_type=pytesseract.Output.DICT)
        for i, tok in enumerate(d["text"]):
            if _accept(tok, float(d["conf"][i])):
                out.append((d["left"][i] / scale, d["top"][i] / scale, d["width"][i] / scale, d["height"][i] / scale))
        if out:
            break
    return out


def _zone_hits(path, zone=None, scale=2, band=150, step=90):
    """Search a zone of the frame with the local-contrast filter. The zone is read in small horizontal bands (a short
    wide strip is what OCR reads reliably; a big busy area is slow and misses faint words). Boxes in canvas pixels."""
    from PIL import Image
    zx, zy, zw, zh = zone or ZONE
    x0, y0 = int(zx * W), int(zy * H)
    x1, y1 = min(W, int((zx + zw) * W)), min(H, int((zy + zh) * H))
    gray = Image.open(path).convert("L")
    top = y0
    while True:
        bot = min(y1, top + band)
        crop = gray.crop((x0, top, x1, bot))
        big = crop.resize((crop.width * scale, crop.height * scale), Image.Resampling.LANCZOS)
        for img in _local_variants(big):
            found = _ocr(img, scale, psms=("11",))
            if found:
                return [(x0 + x, top + y, w_, h_) for x, y, w_, h_ in found]
        if bot >= y1:
            return []
        top += step


def _hits(path, full=False):
    """Boxes of the watermark word in one frame: the usual zone first; `full` also searches the whole picture (slower)."""
    from PIL import Image
    found = _zone_hits(path)
    if found or not full:
        return found
    gray = Image.open(path).convert("L")
    for img in _global_variants(gray):
        found = _ocr(img)
        if found:
            return found
    return []


def _present(path, box):
    """Is the watermark still at (about) `box` in this frame? Same banded search, only in a strip around the box."""
    x, y, w_, h_ = box
    zx, zw = ZONE[0], ZONE[2]
    zone = (zx, max(0.0, (y - 90) / H), zw, min(H - max(0, y - 90), h_ + 180) / H)
    cx, cy = x + w_ / 2, y + h_ / 2
    return any(abs(fx + fw / 2 - cx) < 140 and abs(fy + fh / 2 - cy) < 110 for fx, fy, fw, fh in _zone_hits(path, zone))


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
                box = (int(x * W), int(y * H), int(w * W), int(h * H))
                result.append({"box": box, "tight": box, "start": float(it[4]) if len(it) > 4 else 0.0,
                               "end": float(it[5]) if len(it) > 5 else 1e9})
        except Exception as e:  # noqa: BLE001
            log.warning("WATERMARK_BOXES is not valid JSON (%s)", e)
    try:
        import pytesseract  # noqa: F401
    except Exception as e:  # noqa: BLE001
        log.warning("watermark search skipped (%s) - install tesseract-ocr and pytesseract", str(e)[:100])
        return result
    coarse = frames[::2][:30]                                          # step 1: find WHERE (every other frame)
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(2) as ex:                                  # tesseract is a separate process: 2 cores = 2x faster
        res = list(ex.map(lambda ip: _hits(ip[1][1], full=(ip[0] % 6 == 0)), enumerate(coarse)))
    seen = [(t, hs) for (t, _), hs in zip(coarse, res)]
    boxes = _merge([b for _, hs in seen for b in hs])
    for box in boxes:
        n = sum(1 for _, hs in seen if any(abs(h[0] - box[0]) < box[2] + 90 and abs(h[1] - box[1]) < box[3] + 90 for h in hs))
        if n < min(2, len(coarse)) and not (n == 1 and (len(coarse) < 4 or box[2] >= 100)):
            continue                                                   # a single accidental hit is not a watermark
        with ThreadPoolExecutor(2) as ex:                              # step 2: find WHEN (every frame, small crop)
            flags = list(ex.map(lambda tp: _present(tp[1], box), frames))
        times = [t for (t, _), ok in zip(frames, flags) if ok]
        if not times:
            continue
        x, y, w, h = box
        px, py = max(40, int(w * 0.5)), max(16, int(h * 1.0))         # generous padding: a partial word was found, the mark has a soft glow
        x0, y0 = max(2, x - px), max(2, y - py)
        x1, y1 = min(W - 2, x + w + px), min(H - 2, y + h + py)
        tx0, tx1 = max(0, x - int(w * 0.35)), min(W, x + w + int(w * 0.35))      # a partial word was maybe found: widen
        result.append({"box": (x0, y0, x1 - x0, y1 - y0), "tight": (tx0, max(0, y - 6), tx1 - tx0, h + 12),
                       "start": max(0.0, min(times) - 0.7), "end": max(times) + 0.7})
        log.info("watermark found at x=%d y=%d w=%d h=%d during %.1f-%.1f s", x0, y0, x1 - x0, y1 - y0, min(times), max(times))
    if not result:
        log.info("no watermark words (%s) found", ", ".join(WORDS))
    return result
