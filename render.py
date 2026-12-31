"""Step 5: clean single-colour Arabic captions (ASS/libass), hook, animated like/subscribe end card with your logo,
music with ducking, loudnorm -> MP4."""
import glob
import json
import os
import random
import re
import shutil
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

import watermark
from utils import ASSETS, ROOT, WORK, log, probe, run

W, H, FPS = 1080, 1920, 30


def _ass_color(hex_rgb, default="FFFFFF"):
    """'RRGGBB' -> ASS '&H00BBGGRR'."""
    h = re.sub(r"[^0-9A-Fa-f]", "", hex_rgb or "")
    h = h if len(h) == 6 else default
    return f"&H00{h[4:6]}{h[2:4]}{h[0:2]}".upper()


GOLD, WHITE, DARK = "&H0000C4FF", "&H00FFFFFF", "&H00221009"      # ASS colours are &HAABBGGRR
CAP_COLOR = _ass_color(os.getenv("CAPTION_COLOR", "FFFFFF"))     # ONE caption colour (change with CAPTION_COLOR=RRGGBB)
CAP_Y = int(os.getenv("CAPTION_Y", "1370"))     # vertical centre of the caption pill (px from the top)
MUSIC_VOL = float(os.getenv("MUSIC_VOLUME", "0.16"))     # 0 = no music
PRESET = os.getenv("X264_PRESET", "medium")
CRF = os.getenv("X264_CRF", "16")               # lower = sharper / bigger file (16 is visually lossless for Shorts)
RLM = "\u200f"                                  # right-to-left mark: keeps punctuation (! ، .) on the correct side
LOGO_FILE = ROOT / "logo.png"                   # your channel logo (put it in the repo root)
LOGO_SHAPE = os.getenv("LOGO_SHAPE", "square").lower()     # "square" (default, sits exactly over the source's own corner logo) or "circle"
LOGO_SQUARE = int(os.getenv("LOGO_SQUARE", "60"))          # side of the square logo in px: the friend's square logo is 54 px, a few px more hide it completely
LOGO_POS = (0.917, 0.057, 0.13)                 # avatar centre x, centre y (fractions) and diameter (fraction of width)
PUNCT = "\u060c,.\u061f?!:\u061b"
GFONTS_LIST = "https://fonts.google.com/download/list?family="          # + family name: lists the direct links of its files
FONT_PRESETS = {      # CAPTION_FONT=<name>: (Google Fonts family, file names by preference, width of one letter in em)
    "tajawal": ("Tajawal", ["Tajawal-ExtraBold.ttf", "Tajawal-Bold.ttf"], 0.33),
    "almarai": ("Almarai", ["Almarai-ExtraBold.ttf", "Almarai-Bold.ttf"], 0.34),
    "cairo": ("Cairo", ["Cairo-Bold.ttf"], 0.34),
    "kufi": ("Noto Kufi Arabic", ["NotoKufiArabic-Bold.ttf", "NotoKufiArabic-SemiBold.ttf"], 0.40),
    "readex": ("Readex Pro", ["ReadexPro-Bold.ttf", "ReadexPro-SemiBold.ttf"], 0.36),
    "plex": ("IBM Plex Sans Arabic", ["IBMPlexSansArabic-Bold.ttf"], 0.35),
    "changa": ("Changa", ["Changa-ExtraBold.ttf", "Changa-Bold.ttf"], 0.34),
    "lalezar": ("Lalezar", ["Lalezar-Regular.ttf"], 0.30),
    "alexandria": ("Alexandria", ["Alexandria-ExtraBold.ttf", "Alexandria-Bold.ttf"], 0.40),
}
DEFAULT_FONT = "tajawal"
_WIDTH_BY = {}                                  # letter width (em) of each chosen font file, used to size text without libraqm
VIDEO_FONT_DEFAULT = "alexandria"                # font of the captions spoken in the video (the thumbnail / hook keep CAPTION_FONT)
FALLBACK_FONTS = [      # only used when the chosen font cannot be downloaded
    "https://github.com/google/fonts/raw/main/ofl/almarai/Almarai-ExtraBold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/almarai/Almarai-Bold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-ExtraBold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-Bold.ttf"]
CAP_FS, CAP_MAX_WORDS, CAP_MAX_LETTERS = 72, 4, 22      # caption font size, words and letters allowed in one caption

# end card layout (pixels on the 1080x1920 canvas)
LOGO_D, LOGO_CY = 330, 600                      # big logo: diameter, centre y
ROW_CY, BTN_H = 1000, 130                       # centre y and height of the like / subscribe row
LIKE_X0, LIKE_W = 120, 310
SUB_X0, SUB_W = 460, 500
RED, BLUE, GREY = (236, 28, 52), (62, 166, 255), (74, 74, 78)


# ---------------------------------------------------------------- font
def _loadable(p):
    try:
        ImageFont.truetype(str(p), 20)
        return True
    except OSError:
        return False


def _fetch(url, dest):
    r = requests.get(url, timeout=40)
    r.raise_for_status()
    if len(r.content) < 20000:
        raise RuntimeError("not a font file")
    dest.write_bytes(r.content)
    return dest


def _family_links(family, names):
    """Direct download links of the static files `names` of a Google Fonts family (from Google's own file list)."""
    from urllib.parse import quote
    try:
        txt = requests.get(GFONTS_LIST + quote(family), timeout=30).text
        data = json.loads(txt[txt.index("{"):])
        by_name = {f["filename"].rsplit("/", 1)[-1]: f["url"] for f in data["manifest"]["fileRefs"]}
        return [(n, by_name[n]) for n in names if n in by_name]
    except Exception as e:  # noqa: BLE001
        log.warning("Google Fonts file list for %s unavailable (%s)", family, str(e)[:100])
        return []


def pick_font(env="CAPTION_FONT", default=DEFAULT_FONT):
    """The caption / hook / thumbnail font. Choose it with the variable CAPTION_FONT (tajawal, almarai, cairo, kufi,
    readex, plex, changa, lalezar; default tajawal). Order: a file you put in assets/fonts/, your CAPTION_FONT_URL,
    Google Fonts (static file of the chosen family), then the other families as a fallback."""
    fd = ASSETS / "fonts"
    fd.mkdir(parents=True, exist_ok=True)
    want = os.getenv(env, default).strip().lower()
    order = [want if want in FONT_PRESETS else default] + [k for k in FONT_PRESETS if k != want][:3]
    for name in order[:1]:
        fam, files, k = FONT_PRESETS[name]
        stem = fam.replace(" ", "")
        for p in sorted(fd.glob(f"{stem}*.ttf")):
            if _loadable(p):
                _WIDTH_BY[str(p)] = k
                log.info("%s: %s (your file)", env, p.name)
                return p
    user = os.getenv("CAPTION_FONT_URL", "").strip() if env == "CAPTION_FONT" else ""
    tries = [(user, fd / user.rsplit("/", 1)[1].split("?")[0], 0.34)] if user else []
    for name in order:
        fam, files, k = FONT_PRESETS[name]
        tries += [(url, fd / fn, k) for fn, url in _family_links(fam, files)]
    tries += [(u, fd / u.rsplit("/", 1)[1], 0.34) for u in FALLBACK_FONTS]
    for url, dest, k in tries:
        try:
            if not dest.exists():
                _fetch(url, dest)
            if _loadable(dest):
                _WIDTH_BY[str(dest)] = k
                log.info("%s: %s (from %s)", env, dest.name, url[:70])
                return dest
            dest.unlink(missing_ok=True)
        except Exception as e:  # noqa: BLE001
            log.warning("font download failed (%s): %s", url[:70], str(e)[:100])
    for pat in ("/usr/share/fonts/**/NotoKufiArabic*", "/usr/share/fonts/**/NotoSansArabic*Bold*",
                "/usr/share/fonts/**/DejaVuSans-Bold.ttf"):
        for g in sorted(glob.glob(pat, recursive=True)):
            if _loadable(g):
                log.warning("using the system font %s", Path(g).name)
                return Path(g)
    raise RuntimeError("no Arabic-capable font found (install fonts-noto-core or fonts-dejavu-core)")


def font_names(path):
    """(family for ASS, bold flag) read from the font file itself."""
    fam, style = ImageFont.truetype(str(path), 20).getname()
    return fam, -1 if "bold" in style.lower() else 0


# ---------------------------------------------------------------- ASS subtitles
def ass_time(t):
    cs = int(round(max(0.0, t) * 100))
    h, r = divmod(cs, 360000)
    m, r = divmod(r, 6000)
    s, c = divmod(r, 100)
    return f"{h}:{m:02d}:{s:02d}.{c:02d}"


def clean(s):
    return re.sub(r"[{}\\]", " ", s).replace("\n", " ").strip()


def rtl(text):
    """Arabic text that always reads right-to-left: the RLM marks keep the final ! ? . or ، on the LEFT end."""
    return RLM + clean(text) + RLM


def caption_events(timeline, max_words=CAP_MAX_WORDS, max_letters=CAP_MAX_LETTERS):
    """[(start, end, text)]: balanced chunks that end at punctuation, at most `max_words` words and `max_letters`
    letters, so a caption always fits on ONE line. With real word times (Gemini voice + Whisper alignment) every chunk is
    shown exactly while it is spoken; otherwise its time share is proportional to its length. A chunk stays on screen
    until the next one starts (no flicker)."""
    ev = []
    for seg in timeline:
        words = clean(seg["text"]).split()
        if not words:
            continue
        clauses, cur = [], []
        for w in words:
            cur.append(w)
            if w[-1] in PUNCT:
                clauses.append(cur)
                cur = []
        if cur:
            clauses.append(cur)
        chunks = []
        for cl in clauses:
            letters = sum(len(w) for w in cl)
            parts = min(len(cl), max(-(-len(cl) // max_words), -(-letters // max_letters)))
            base, extra = divmod(len(cl), parts)
            i = 0
            for p in range(parts):
                n = base + (1 if p < extra else 0)
                chunks.append(cl[i:i + n])
                i += n
        real = seg.get("words")
        if real and len(real) == len(words):
            idx = 0
            for k, c in enumerate(chunks):
                s = real[idx][1]
                idx += len(c)
                e = real[idx][1] if idx < len(real) and k < len(chunks) - 1 else real[idx - 1][2] + 0.15
                ev.append((s, max(e, s + 0.25), " ".join(c)))
            continue
        wts = [sum(len(w) for w in c) + len(c) + (3 if c[-1][-1] in PUNCT else 0) for c in chunks]
        t, total = seg["start"], sum(wts)
        for k, (c, wt) in enumerate(zip(chunks, wts)):
            d = (seg["end"] - seg["start"]) * wt / total
            end = seg["end"] + 0.1 if k == len(chunks) - 1 else t + d
            ev.append((t, end, " ".join(c)))
            t += d
    return ev


_RAQM = []


def text_width(font, text, size):
    """Width in pixels of one line of Arabic text. With libraqm Pillow measures the connected letters; without it
    (the usual case on GitHub runners) Pillow would measure every letter in its wide isolated form, about 2x too wide,
    so a calibrated estimate for connected Arabic text (Cairo Bold) is used instead."""
    text = re.sub("[\u064B-\u0652\u0640]", "", text)
    if not _RAQM:
        from PIL import features
        _RAQM.append(bool(features.check("raqm")))
    if _RAQM[0]:
        try:
            return ImageFont.truetype(str(font), size, layout_engine=ImageFont.Layout.RAQM).getlength(text)
        except Exception:  # noqa: BLE001
            pass
    return size * (_WIDTH_BY.get(str(font), 0.36) * len(text.replace(" ", "")) + 0.24 * text.count(" "))


def rrect(w, h, rad):
    """ASS vector path of a rounded rectangle (w x h, corner radius rad)."""
    k = round(0.5523 * rad)
    w, h, rad = round(w), round(h), round(rad)
    return (f"m {rad} 0 l {w - rad} 0 b {w - rad + k} 0 {w} {rad - k} {w} {rad} l {w} {h - rad} "
            f"b {w} {h - rad + k} {w - rad + k} {h} {w - rad} {h} l {rad} {h} b {rad - k} {h} 0 {h - rad + k} 0 {h - rad} "
            f"l 0 {rad} b 0 {rad - k} {rad - k} 0 {rad} 0")


def caption_events_ass(font, timeline, anchor=None):
    """Captions like a professionally edited short: bold modern font, thin dark outline + soft shadow (no box), one phrase at a
    time. Each phrase POPS in (rises 22 px with a small overshoot while fading in) and, when there is a pause before the next one,
    fades out softly; phrases that follow each other swap instantly (no flicker). `anchor` = (x, y) puts the captions over a
    watermark in the middle of the picture."""
    out = []
    ax, ay = anchor if anchor else (540, CAP_Y)
    evs = caption_events(timeline)
    for k, (s, e, text) in enumerate(evs):
        fs = CAP_FS
        tw = text_width(font, text, fs)
        if tw > 900:                                   # keep the text inside the screen
            fs = int(fs * 900 / tw)
            tw = text_width(font, text, fs)
        cx = min(max(ax, tw / 2 + 50), W - tw / 2 - 50)
        nxt = evs[k + 1][0] if k + 1 < len(evs) else None
        if nxt is not None and nxt - e < 0.30:
            e = nxt                                    # next phrase follows at once: this one ends exactly when it starts
            fade_out = 0                               # (never two captions on screen at the same time)
        else:
            fade_out = 140
        tag = (f"\\an5\\move({int(cx)},{int(ay) + 22},{int(cx)},{int(ay)},0,170)\\fs{fs}\\fad(80,{fade_out})\\blur0.9"
               f"\\fscx84\\fscy84\\t(0,150,\\fscx106\\fscy106)\\t(150,250,\\fscx100\\fscy100)")
        out.append(dlg(s, e, "Cap", f"{{{tag}}}{rtl(text)}", 1))
    return out


def ass_header(font, cap_font=None):
    fn, b = font_names(font)
    cfn, cb = font_names(cap_font or font)

    def st(name, size, c1, c2, outc, back, border, outline, shadow, align, mh=80, mv=60, own=None):
        f_, b_ = (cfn, cb) if own == "cap" else (fn, b)
        return (f"Style: {name},{f_},{size},{c1},{c2},{outc},{back},{b_},0,0,0,100,100,0,0,{border},{outline},"
                f"{shadow},{align},{mh},{mh},{mv},1")
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        st("Cap", CAP_FS, CAP_COLOR, CAP_COLOR, "&H00160D08", "&H78000000", 1, 4, 2, 5, 0, 0, own="cap"),
        st("Hook", 76, WHITE, WHITE, DARK, "&H50000000", 1, 0, 2, 5, 0, 0),
        st("Badge", 58, DARK, DARK, GOLD, "&H00000000", 3, 16, 0, 7, 0, 0),
        st("ThumbA", 140, WHITE, WHITE, DARK, "&H80000000", 1, 9, 4, 5, 0, 0),
        st("ThumbB", 140, GOLD, GOLD, DARK, "&H80000000", 1, 9, 4, 5, 0, 0),
        st("Btn", 54, WHITE, WHITE, "&H00000000", "&H00000000", 1, 0, 0, 5, 0, 0),
        st("Brand", 44, WHITE, WHITE, DARK, "&H80000000", 1, 5, 0, 9, 0, 0),
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"])


def dlg(start, end, style, text, layer=0):
    return f"Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{text}"


def brand_line(job, T):
    """Your channel name: inside the frosted stamp when there is one, otherwise under the top-right avatar."""
    if not job.get("brand"):
        return ""
    if job.get("stamp"):
        pw, ph, px, py = stamp_geom(job["stamp"])
        bx = px + ph + (pw - ph) // 2 if LOGO_FILE.exists() else px + pw // 2
        return dlg(0, T, "Brand", f"{{\\an5\\pos({bx},{py + ph // 2})\\fs40}}{clean(job['brand'])}", 5)
    by = int(LOGO_POS[1] * H + LOGO_SQUARE / 2 + 12) if LOGO_SHAPE != "circle" else 215
    return dlg(0, job.get("body_end", T), "Brand", f"{{\\an9\\pos(1032,{by})}}{clean(job['brand'])}", 3)


def badge_line(job, T):
    """Optional badge (set BADGE_TEXT to bring it back). Off by default."""
    if not job.get("badge"):
        return ""
    return dlg(0, job.get("body_end", T), "Badge", f"{{\\an7\\pos(48,150)}}{rtl(job['badge'])}", 3)


def end_times(job):
    """(t_end, t_like, t_sub, T): end card start, 'like' click, 'subscribe' click, total length."""
    t_end = job["body_end"]
    return t_end, t_end + 1.5, t_end + 2.1, t_end + job["end_len"]


def wrap_two(font, text, fs, max_w=640):
    """Split a long line into two balanced lines (reading order kept), so the banner stays short instead of very long."""
    words = text.split()
    if text_width(font, text, fs) <= max_w or len(words) < 3:
        return [text]
    best = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        m = max(text_width(font, a, fs), text_width(font, b, fs))
        if best is None or m < best[0]:
            best = (m, a, b)
    return [best[1], best[2]]


def hook_events(font, text, t0=0.3, t1=3.3, fs=74, y=370):
    """Opening hook: a dark rounded banner with a thin gold frame and white text in the upper third. Long hooks use two
    short lines (a compact banner, not a long strip). Slides down with a small pop, stays ~3 s, fades out."""
    lines = wrap_two(font, text, fs)
    tw = max(text_width(font, ln, fs) for ln in lines)
    if tw > 860:
        fs = int(fs * 860 / tw)
        tw = max(text_width(font, ln, fs) for ln in lines)
    ph, pw = int(fs * (1.5 + 1.15 * (len(lines) - 1))), tw + 2 * 48
    rad = min(ph / 2, 58)
    body = "\\N".join(rtl(ln) for ln in lines)
    anim = (f"\\an5\\move(540,{y - 40},540,{y},0,420)\\fad(220,300)\\fscx86\\fscy86"
            f"\\t(0,300,\\fscx104\\fscy104)\\t(300,460,\\fscx100\\fscy100)")
    return [dlg(t0, t1, "Hook", f"{{{anim}\\p1\\bord0\\shad0\\1c&H00C4FF&\\1a&H00&}}{rrect(pw + 12, ph + 12, rad + 6)}", 3),
            dlg(t0, t1, "Hook", f"{{{anim}\\p1\\bord0\\shad0\\1c&H1F120C&\\1a&H1A&}}{rrect(pw, ph, rad)}", 4),
            dlg(t0, t1, "Hook", f"{{{anim}\\fs{fs}}}{body}", 5)]


def make_ass(font, job, T, anchor=None, cap_font=None):
    cap_font = cap_font or font
    out = [ass_header(font, cap_font)]
    out += caption_events_ass(cap_font, job["timeline"], anchor) + caption_events_ass(cap_font, [job["cta"]])
    out += hook_events(font, job["hook"])
    out.append(badge_line(job, T))
    out.append(brand_line(job, T))
    # end card texts (the pictures - logo, pills, icons - are overlays made in make_endcard_assets)
    t_end, t_like, t_sub, _ = end_times(job)
    t_btn = t_end + 0.6
    slide = "\\move({x},{y1},{x},{y2},0,500)\\fad(300,0)"
    if job.get("brand"):
        t_b = t_end + 0.2
        out.append(dlg(t_b, T, "Brand", f"{{\\an5\\fs64\\move(540,{LOGO_CY + LOGO_D // 2 + 100 + 80},540,"
                                       f"{LOGO_CY + LOGO_D // 2 + 100},0,500)\\fad(300,0)}}{clean(job['brand'])}", 6))
    lx, sx = LIKE_X0 + int(LIKE_W * 0.65), SUB_X0 + int(SUB_W * 0.60)
    out.append(dlg(t_btn, T, "Btn", f"{{\\an5{slide.format(x=lx, y1=ROW_CY + 80, y2=ROW_CY)}}}{rtl('أعجبني')}", 6))
    out.append(dlg(t_btn, t_sub, "Btn", f"{{\\an5{slide.format(x=sx, y1=ROW_CY + 80, y2=ROW_CY)}}}{rtl('اشترك')}", 6))
    out.append(dlg(t_sub, T, "Btn", f"{{\\an5\\pos({sx},{ROW_CY})}}{rtl('تم الاشتراك')}", 6))
    return "\n".join(x for x in out if x) + "\n"


# ---------------------------------------------------------------- thumbnail
def best_frame(video, duration, work):
    """The best frame among ten candidates: sharp, well lit (not a dark corner) and colourful."""
    best, best_score, best_t = None, -1.0, 0.0
    for i, frac in enumerate((0.08, 0.17, 0.26, 0.35, 0.44, 0.53, 0.62, 0.71, 0.80, 0.90)):
        f = work / f"cand_{i}.png"
        try:
            run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-ss", f"{max(0.0, duration * frac):.2f}", "-i", abspath(video),
                 "-frames:v", "1", abspath(f)])
            rgb = np.asarray(Image.open(f).convert("RGB").resize((270, 480))).astype(np.float32)
        except Exception:  # noqa: BLE001
            continue
        a = rgb.mean(axis=2)
        lap = 4 * a[1:-1, 1:-1] - a[:-2, 1:-1] - a[2:, 1:-1] - a[1:-1, :-2] - a[1:-1, 2:]
        light = 1.0 - min(1.0, abs(float(a.mean()) - 125) / 110)          # best around mid brightness
        dark = float((a < 40).mean())                                    # share of black pixels
        color = float((rgb.max(axis=2) - rgb.min(axis=2)).mean()) / 255
        score = (float(lap.var()) ** 0.5) * (0.2 + light) * (1 - 0.8 * dark) * (0.6 + color)
        if score > best_score:
            best, best_score, best_t = f, score, duration * frac
    if best is None:
        raise RuntimeError("could not read a frame for the thumbnail")
    return best, best_t


def make_thumbnail(job, font, work, out, wms=()):
    """Professional thumbnail: the best frame, a smooth dark gradient, a two-line title (white + gold) in Cairo,
    a small gold accent, and your logo (+ channel name) in the top-left corner."""
    meta = probe(job["video"])
    frame, t_frame = best_frame(job["video"], meta["duration"], work)
    parts, last = fit_chain(probe(frame), job.get("cover"))
    here = [dict(b, start=0.0, end=1e9) for b in wms if b["start"] <= t_frame * float(job.get("video_stretch") or 1.0) <= b["end"]]
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", abspath(frame), "-filter_complex", ";".join(parts),
         "-map", f"[{last}]", "-frames:v", "1", abspath(work / "thumb_base.png")], cwd=work)
    im = Image.open(work / "thumb_base.png").convert("RGB")
    if here:                                                    # the same invisible watermark removal as in the video
        try:
            import cv2
            bgr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
            for b in here:
                bgr = clean_frame(bgr, tuple(int(v) for v in b.get("tight", b["box"])))
            im = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        except Exception as e:  # noqa: BLE001
            log.warning("could not clean the thumbnail watermark (%s)", str(e)[:100])
    im = ImageEnhance.Color(ImageEnhance.Contrast(im).enhance(1.10)).enhance(1.15)
    arr = np.asarray(im).astype(np.float32)
    yy = np.linspace(0, 1, H, dtype=np.float32)
    bottom = np.clip((yy - 0.40) / 0.60, 0, 1) ** 1.5 * 0.90                 # smooth dark gradient under the title
    top = np.clip(1 - yy / 0.16, 0, 1) ** 1.5 * 0.45                           # a little dark behind the logo
    arr *= (1 - np.maximum(bottom, top))[:, None, None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).convert("RGBA")

    lines = [x for x in (job.get("thumb") or []) if x] or [job["hook"]]
    sizes = []
    for ln in lines:
        fs = 150
        tw = text_width(font, ln, fs)
        sizes.append(int(fs * min(1.0, 940 / tw)))
    gap = 16
    total = sum(sizes) + gap * (len(sizes) - 1)
    top_y = 1650 - total
    ev, y = [], top_y
    for k, (ln, fs) in enumerate(zip(lines, sizes)):
        ev.append(dlg(0, 5, "ThumbA" if k == 0 else "ThumbB", f"{{\\an5\\pos(540,{int(y + fs / 2)})\\fs{fs}}}{rtl(ln)}", 2))
        y += fs + gap
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((540 - 70, top_y - 40, 540 + 70, top_y - 28), radius=6, fill=(255, 196, 0, 255))   # gold accent

    if LOGO_FILE.exists():                                                      # logo top-right, like in the video
        d_av = int(LOGO_POS[2] * W)
        aw, ah = make_avatar(LOGO_FILE, work / "thumb_logo.png", d_av)
        im.alpha_composite(Image.open(work / "thumb_logo.png"), (int(LOGO_POS[0] * W - aw / 2), int(LOGO_POS[1] * H - ah / 2)))
        brand = clean(job.get("brand") or "")
        if brand:
            ev.append(dlg(0, 5, "Brand", f"{{\\an9\\pos(1032,215)}}{brand}", 3))
    im.convert("RGB").save(work / "thumb_final.png")
    (work / "thumb.ass").write_text("\n".join([ass_header(font)] + ev) + "\n", encoding="utf-8")
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", "thumb_final.png", "-vf", "ass=thumb.ass:fontsdir=fonts",
         "-frames:v", "1", "-q:v", "2", abspath(out)], cwd=work)
    return out


# ---------------------------------------------------------------- audio assets (self-made = royalty free)
def make_music(path, secs=32):
    """Very soft ambient pad (Am - F - C - G, 8 s each) with a slow, gentle bell arpeggio. No drums, no bass pulse:
    it stays in the background. Synthesised by FFmpeg, so there are no licence issues."""
    chords = [(220.0, 261.63, 329.63), (174.61, 220.0, 261.63), (261.63, 329.63, 392.0), (196.0, 246.94, 293.66)]
    terms = []
    for k, notes in enumerate(chords):
        on = f"between(mod(t,32),{8 * k},{8 * k + 8})"
        env = "pow(sin(PI*mod(t,8)/8),1.4)"
        pad = "+".join(f"sin(2*PI*{f}*t+0.4*sin(2*PI*0.22*t))" for f in notes)
        arp = "+".join(f"0.9*sin(2*PI*{f * 2}*t)*exp(-3.2*mod(t+3-{j},3))" for j, f in enumerate(notes))
        terms.append(f"{on}*(0.075*({pad})*{env}+0.05*({arp}))")
    expr = "+".join(terms)
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc=exprs='{expr}':s=48000:d={secs}",
         "-af", "lowpass=f=5000,aecho=0.8:0.6:420:0.25,pan=stereo|c0=c0|c1=c0,alimiter=limit=0.9", path])


def make_sfx(path):
    """A very light, short 'bubble pop' (a quick rising blip): modern and quiet, nothing like a bell or a ring."""
    expr = ("0.30*sin(2*PI*(480*t+2600*t*t))*exp(-30*t)*min(1,t/0.004)+0.08*sin(2*PI*(960*t+5200*t*t))*exp(-45*t)")
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc=exprs='{expr}':s=48000:d=0.3",
         "-af", "lowpass=f=4500,pan=stereo|c0=c0|c1=c0", "-ar", "48000", path])


def ensure_assets():
    """(music, sfx). Put your own royalty-free mp3 files in assets/music/ to replace the generated music."""
    ASSETS.mkdir(exist_ok=True)
    mine = [str(p) for p in sorted((ASSETS / "music").glob("*")) if p.suffix.lower() in (".mp3", ".m4a", ".wav", ".ogg")]
    music = random.choice(mine) if mine else str(ASSETS / "soft_music.wav")
    sfx = str(ASSETS / "pop.wav")
    if not mine and not os.path.exists(music):
        make_music(music)
    if not os.path.exists(sfx):
        make_sfx(sfx)
    return music, sfx


# ---------------------------------------------------------------- video
def _art_box(im):
    """Bounding box of the real artwork of a logo on a white (or transparent) background, without the stray white lines."""
    a = np.asarray(im.convert("RGBA")).astype(np.int32)
    opaque = a[:, :, 3] > 10
    ink = opaque & (a[:, :, :3].min(axis=2) < 235)                   # anything that is not (nearly) white
    if ink.sum() < 50:
        return (0, 0, im.width, im.height), False
    cols, rows = ink.mean(axis=0), ink.mean(axis=1)
    xs, ys = np.flatnonzero(cols > 0.015), np.flatnonzero(rows > 0.015)    # ignore thin stray lines / dust
    x0, x1, y0, y1 = xs[0], xs[-1] + 1, ys[0], ys[-1] + 1
    box = ink[y0:y1, x0:x1]
    t = max(2, int(0.04 * min(box.shape)))                              # the outer band of the box
    band = np.concatenate([box[:t].ravel(), box[-t:].ravel(), box[:, :t].ravel(), box[:, -t:].ravel()])
    return (int(x0), int(y0), int(x1), int(y1)), bool(band.mean() > 0.6)   # True = a filled picture (e.g. a dark square)


def make_square_logo(src, out, size):
    """The channel logo as a small crisp rounded square of exactly `size` px (no shadow, no padding), so it can sit exactly
    over the corner logo of the source video and hide it completely. A filled logo (a picture with its own background) is
    cropped to the artwork and fills the square; line art on white keeps a small margin. Thin gold frame."""
    raw = Image.open(src).convert("RGBA")
    im = Image.new("RGB", raw.size, "white")
    im.paste(raw, mask=raw.getchannel("A"))
    (x0, y0, x1, y1), filled = _art_box(raw)
    w, h = x1 - x0, y1 - y0
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    if filled:
        inset = int(0.012 * min(w, h))
        side = min(w, h) - 2 * inset
        square = im.crop((cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side))
    else:
        half = max(w, h) // 2 + int(0.06 * max(w, h))
        square = Image.new("RGB", (2 * half, 2 * half), "white")
        square.paste(im, (half - cx, half - cy))
    S = 4
    big = size * S
    face = square.resize((big, big), Image.Resampling.LANCZOS).convert("RGBA")
    mask = Image.new("L", (big, big), 0)
    rad = max(3, int(size * 0.14)) * S
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, big - 1, big - 1), radius=rad, fill=255)
    ring = max(1, size // 30) * S
    framed = Image.new("RGBA", (big, big), (255, 196, 0, 255))        # gold frame = the colour behind a slightly smaller picture
    inner = Image.new("L", (big, big), 0)
    ImageDraw.Draw(inner).rounded_rectangle((ring, ring, big - 1 - ring, big - 1 - ring), radius=max(2, rad - ring), fill=255)
    framed.paste(face, (0, 0), inner)
    framed.putalpha(mask)
    framed.resize((size, size), Image.Resampling.LANCZOS).save(out)
    return size, size


def make_avatar(src, out, d):
    """Round channel avatar from logo.png with a gold ring and soft shadow. A logo that is a filled picture (a square with its
    own background) is cropped to the artwork and enlarged to FILL the circle - no white margins or lines. A line-art logo
    on white keeps a small margin. The circle itself keeps its size. Returns the size of the picture."""
    raw = Image.open(src).convert("RGBA")
    im = Image.new("RGB", raw.size, "white")
    im.paste(raw, mask=raw.getchannel("A"))
    (x0, y0, x1, y1), filled = _art_box(raw)
    w, h = x1 - x0, y1 - y0
    zoom = float(os.getenv("LOGO_ZOOM", "1.0"))
    if filled:
        inset = int(0.012 * min(w, h))                                  # drop the anti-aliased white fringe at the edge
        x0, y0, x1, y1 = x0 + inset, y0 + inset, x1 - inset, y1 - inset
        side = int(min(x1 - x0, y1 - y0) / max(zoom, 1.0))             # a square that fills the circle (corners are cut)
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        square = im.crop((cx - side // 2, cy - side // 2, cx - side // 2 + side, cy - side // 2 + side))
    else:
        half = max(w, h) // 2 + int(0.06 * max(w, h))
        cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
        square = Image.new("RGB", (2 * half, 2 * half), "white")
        square.paste(im, (half - cx, half - cy))
    S, ring = 4, max(3, d // 18)
    big = d * S
    face = square.resize((big - 2 * ring * S, big - 2 * ring * S), Image.Resampling.LANCZOS)
    av = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    ImageDraw.Draw(av).ellipse((0, 0, big - 1, big - 1), fill=(255, 196, 0, 255))
    mask = Image.new("L", face.size, 0)
    ImageDraw.Draw(mask).ellipse((0, 0, face.width - 1, face.height - 1), fill=255)
    av.paste(face, (ring * S, ring * S), mask)
    av = av.resize((d, d), Image.Resampling.LANCZOS)
    pad = d // 6
    canvas = Image.new("RGBA", (d + 2 * pad, d + 2 * pad), (0, 0, 0, 0))
    shadow = Image.new("RGBA", (d, d), (0, 0, 0, 255))
    shadow.putalpha(av.getchannel("A").point(lambda p: p * 150 // 255))
    canvas.paste(shadow, (pad, pad + d // 28), shadow)
    canvas = canvas.filter(ImageFilter.GaussianBlur(d // 22))
    canvas.alpha_composite(av, (pad, pad))
    canvas.save(out)
    return canvas.size


def abspath(p):
    return str(Path(p).resolve())


def stamp_geom(stamp):
    """(w, h, x, y) in pixels of the frosted stamp given as (cx, cy, w, h) fractions."""
    pw, ph = int(stamp[2] * W), int(stamp[3] * H)
    return pw, ph, int(stamp[0] * W - pw / 2), int(stamp[1] * H - ph / 2)


def make_stamp_mask(path, w, h):
    m = Image.new("L", (w * 4, h * 4), 0)
    ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), radius=h * 2, fill=255)
    m.resize((w, h), Image.Resampling.LANCZOS).save(path)


def branding(cur, job, work, first_idx):
    """Your logo over the original channel's logo + a frosted stamp over its text watermark.
    Returns (extra input files, filter parts, last label)."""
    ins, fx = [], []

    def add(p):
        ins.append(abspath(p))
        return first_idx + len(ins) - 1

    has_logo, brand = LOGO_FILE.exists(), job.get("brand")
    if job.get("stamp"):
        pw, ph, px, py = stamp_geom(job["stamp"])
        make_stamp_mask(work / "mask.png", pw, ph)
        mi = add(work / "mask.png")
        fx += [f"[{cur}]split=2[sa][sb]", f"[sb]crop={pw}:{ph}:{px}:{py},boxblur=18:3,eq=brightness=-0.32[sbl]",
               f"[{mi}:v]format=gray[sm]", "[sbl][sm]alphamerge[sp]", f"[sa][sp]overlay={px}:{py}[st]"]
        cur = "st"
        if has_logo:
            aw, ah = make_avatar(LOGO_FILE, work / "avatar_small.png", ph - 20)
            ax = px + (ph // 2 if brand else pw // 2) - aw / 2
            ai = add(work / "avatar_small.png")
            fx.append(f"[{cur}][{ai}:v]overlay=x={int(ax)}:y={int(py + ph / 2 - ah / 2)}[st2]")
            cur = "st2"
    if has_logo and LOGO_SHAPE != "circle":
        cx, cy, _ = job.get("logo_pos") or LOGO_POS
        make_square_logo(LOGO_FILE, work / "logo_square.png", LOGO_SQUARE)
        ai = add(work / "logo_square.png")
        fx.append(f"[{cur}][{ai}:v]overlay=x={int(cx * W - LOGO_SQUARE / 2)}:y={int(cy * H - LOGO_SQUARE / 2)}[lg]")
        cur = "lg"
    elif has_logo:
        cx, cy, dia = job.get("logo_pos") or LOGO_POS
        aw, ah = make_avatar(LOGO_FILE, work / "avatar.png", int(dia * W))
        ai = add(work / "avatar.png")
        fx.append(f"[{cur}][{ai}:v]overlay=x={int(cx * W - aw / 2)}:y={int(cy * H - ah / 2)}[lg]")
        cur = "lg"
    return ins, fx, cur


def fit_chain(meta, cover, stretch=1.0):
    """Filter parts that turn any source into 1080x1920 (blurred background for non-vertical videos), sharpen a
    little when the source had to be enlarged, and blur the band `cover` = (y0, y1) (fractions of the height) where
    the original Hindi captions are burned in."""
    pts = f"setpts={stretch:.5f}*PTS," if stretch > 1.005 else ""
    sharp = "unsharp=luma_msize_x=5:luma_msize_y=5:luma_amount=0.7:chroma_msize_x=3:chroma_msize_y=3:chroma_amount=0.3"
    if meta["height"] >= 1.5 * meta["width"]:
        parts = [f"[0:v]{pts}fps={FPS},scale={W}:{H}:flags=lanczos:force_original_aspect_ratio=increase,crop={W}:{H}"
                 + (f",{sharp}" if meta["width"] < W * 0.95 else "") + "[fit]"]
    else:
        parts = [f"[0:v]{pts}fps={FPS},split=2[a][b]",
                 f"[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,gblur=sigma=5,"
                 f"scale={W}:{H}:flags=bicubic,eq=brightness=-0.12:saturation=1.15[bg]",
                 f"[b]scale={W}:1500:flags=lanczos:force_original_aspect_ratio=decrease"
                 + (f",{sharp}" if meta["width"] < W * 0.95 else "") + "[fg]",
                 "[bg][fg]overlay=(W-w)/2:(H-h)/2[fit]"]
    last = "fit"
    if cover:
        y0, y1 = int(cover[0] * H), int(cover[1] * H)
        parts += ["[fit]split=2[p][q]", f"[q]crop={W}:{y1 - y0}:0:{y0},boxblur=40:4,eq=brightness=-0.3[blur]",
                  f"[p][blur]overlay=0:{y0}[cov]"]
        last = "cov"
    return parts, last


# ---------------------------------------------------------------- end card pictures
def _pill_layer(w, h, fill, outline=None):
    S = 4
    im = Image.new("RGBA", (w * S, h * S), (0, 0, 0, 0))
    ImageDraw.Draw(im).rounded_rectangle((0, 0, w * S - 1, h * S - 1), radius=h * S // 2, fill=fill,
                                         outline=outline, width=(4 * S if outline else 0))
    return im.resize((w, h), Image.Resampling.LANCZOS)


def _icon(kind, size, color=(255, 255, 255, 255)):
    """Thumbs-up or bell drawn with shapes (no emoji font needed), anti-aliased through 4x supersampling."""
    S = 4
    im = Image.new("RGBA", (size * S, size * S), (0, 0, 0, 0))
    d, k = ImageDraw.Draw(im), size * S / 100.0
    if kind == "like":
        d.rounded_rectangle((6 * k, 44 * k, 26 * k, 92 * k), radius=4 * k, fill=color)
        pts = [(33, 46), (48, 14), (58, 12), (65, 19), (63, 34), (58, 44), (88, 44), (95, 52), (91, 60), (95, 67),
               (90, 75), (93, 82), (86, 90), (33, 90)]
        pts = [(x * k, y * k) for x, y in pts]
        d.polygon(pts, fill=color)
        d.line(pts + [pts[0]], fill=color, width=int(3 * k), joint="curve")
    else:  # bell
        d.ellipse((46 * k, 8 * k, 54 * k, 18 * k), fill=color)
        d.ellipse((24 * k, 16 * k, 76 * k, 68 * k), fill=color)
        d.polygon([(24 * k, 42 * k), (76 * k, 42 * k), (86 * k, 74 * k), (14 * k, 74 * k)], fill=color)
        d.rounded_rectangle((10 * k, 72 * k, 90 * k, 80 * k), radius=4 * k, fill=color)
        d.ellipse((40 * k, 82 * k, 60 * k, 98 * k), fill=color)
    return im.resize((size, size), Image.Resampling.LANCZOS)


def make_button_row(path, liked, subscribed):
    """The like + subscribe row (transparent PNG, 880x180). States: idle -> liked (blue) -> subscribed (grey + bell)."""
    pad_x, pad_y = LIKE_X0 - 20, ROW_CY - 90
    row = Image.new("RGBA", (SUB_X0 + SUB_W + 20 - pad_x, 180), (0, 0, 0, 0))
    shadow = Image.new("RGBA", row.size, (0, 0, 0, 0))
    y = 90 - BTN_H // 2
    specs = [(LIKE_X0 - pad_x, LIKE_W, (62, 166, 255, 255) if liked else (255, 255, 255, 46),
              None if liked else (255, 255, 255, 235), "like"),
             (SUB_X0 - pad_x, SUB_W, GREY + (255,) if subscribed else RED + (255,), None, "bell")]
    for x, w, fill, outline, kind in specs:
        sh = _pill_layer(w, BTN_H, (0, 0, 0, 150))
        shadow.alpha_composite(sh, (x, y + 8))
    row.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(10)))
    for x, w, fill, outline, kind in specs:
        row.alpha_composite(_pill_layer(w, BTN_H, fill, outline), (x, y))
        row.alpha_composite(_icon(kind, 64), (x + 34, 90 - 32))
    row.save(path)
    return pad_x, pad_y


def make_endcard_assets(video, work):
    """Pictures for the end card: blurred last frame (instead of black), big logo, 3 states of the button row.
    Returns a dict of paths + the button row position."""
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-sseof", "-0.4", "-i", abspath(video), "-frames:v", "1",
         "last.png"], cwd=work)
    im = Image.open(work / "last.png").convert("RGB")
    s = max(W / im.width, H / im.height)
    im = im.resize((int(im.width * s) + 1, int(im.height * s) + 1), Image.Resampling.BILINEAR)
    left, top = (im.width - W) // 2, (im.height - H) // 2
    im = im.crop((left, top, left + W, top + H)).filter(ImageFilter.GaussianBlur(34))
    arr = np.asarray(im).astype(np.float32) * 0.52                                    # darker, never pure black
    yy = np.linspace(-1, 1, H, dtype=np.float32)[:, None, None]
    xx = np.linspace(-1, 1, W, dtype=np.float32)[None, :, None]
    arr *= 1.0 - 0.35 * np.clip(xx ** 2 + yy ** 2 - 0.35, 0, 1)                       # soft vignette
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(work / "endbg.png")
    res = {"bg": work / "endbg.png"}
    if LOGO_FILE.exists():
        aw, ah = make_avatar(LOGO_FILE, work / "endlogo.png", LOGO_D)
        res["logo"] = work / "endlogo.png"
        res["logo_xy"] = (W // 2 - aw // 2, LOGO_CY - ah // 2)
    for name, (liked, sub) in {"a": (False, False), "b": (True, False), "c": (True, True)}.items():
        res["pos"] = make_button_row(work / f"btn_{name}.png", liked, sub)
        res["btn_" + name] = work / f"btn_{name}.png"
    return res


def sample_frames(video, meta, cover, stretch, work, fps=1.5, limit=90):
    """Frames of the FITTED 1080x1920 video (same picture the viewer sees) for the watermark search: [(time, path)]."""
    parts, last = fit_chain(meta, cover, stretch)
    d = work / "wm"
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", abspath(video), "-filter_complex",
         ";".join(parts + [f"[{last}]fps={fps}[s]"]), "-map", "[s]", "-frames:v", str(limit), "-q:v", "3",
         abspath(d / "f_%03d.jpg")])
    return [((i) / fps, p) for i, p in enumerate(sorted(d.glob("f_*.jpg")))]


def clean_frame(frame, rect):
    """Erase the strokes of a faint text mark inside `rect` = (x, y, w, h) of a BGR frame: only the pixels that stand out
    from their surroundings (the letters and their soft edge) are rebuilt from the neighbouring picture (inpainting), so
    nothing is left behind - unlike a blur or a box."""
    import cv2
    x, y, w, h = rect
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(frame.shape[1], x + w), min(frame.shape[0], y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return frame
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
    d = gray - cv2.GaussianBlur(gray, (0, 0), 4)
    sel = d[y0:y1, x0:x1]
    # a light mark (the usual white / grey one) or a dark one: use ONE polarity only (the one with the stronger peaks),
    # otherwise natural texture is rebuilt as well and smears
    light = float(np.percentile(sel, 98)) >= -float(np.percentile(sel, 2))
    mask = np.zeros(gray.shape, np.uint8)
    mask[y0:y1, x0:x1] = ((sel > 8) if light else (sel < -8)).astype(np.uint8) * 255
    mask = cv2.dilate(mask, np.ones((9, 9), np.uint8), iterations=1)
    return cv2.inpaint(frame, mask, 3, cv2.INPAINT_TELEA)


def inpaint_patch(video, meta, cover, stretch, wm, work, k):
    """Small video (only the area around the mark, only while the mark is visible) with the mark erased; render.build
    pastes it over the main video. Returns {path, x, y, start, end}."""
    import subprocess
    x, y, w, h = [int(v) for v in wm["box"]]
    x, y = x - x % 2, y - y % 2
    w, h = min(W - x, w) // 2 * 2, min(H - y, h) // 2 * 2
    tx, ty, tw, th = [int(v) for v in wm.get("tight", wm["box"])]
    rect = (tx - x, ty - y, tw, th)
    s, e = wm["start"], min(wm["end"], meta["duration"] * stretch)
    parts, last = fit_chain(meta, cover, stretch)
    src = ["ffmpeg", "-v", "error", "-nostdin", "-i", abspath(video), "-filter_complex",
           ";".join(parts + [f"[{last}]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS,fps={FPS},crop={w}:{h}:{x}:{y}[p]"]),
           "-map", "[p]", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    out = work / f"wm_patch_{k}.mp4"
    enc = ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-",
           "-c:v", "libx264", "-crf", "10", "-preset", "fast", "-pix_fmt", "yuv420p", abspath(out)]
    pin = subprocess.Popen(src, stdout=subprocess.PIPE)
    pout = subprocess.Popen(enc, stdin=subprocess.PIPE)
    size, n = w * h * 3, 0
    while True:
        buf = pin.stdout.read(size)
        if len(buf) < size:
            break
        pout.stdin.write(clean_frame(np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy(), rect).tobytes())
        n += 1
    pin.stdout.close()
    pout.stdin.close()
    pin.wait()
    pout.wait()
    if n == 0 or pout.returncode != 0:
        raise RuntimeError("could not build the watermark patch")
    return {"path": out, "x": x, "y": y, "start": s, "end": e}


def cover_filters(cur, boxes, tag="w"):
    """Fallback without OpenCV: FFmpeg's delogo on a small crop, pasted back only while the mark is visible."""
    parts = []
    for k, b in enumerate(boxes):
        x, y, w, h = b["box"]
        m = 10
        cx, cy = max(0, x - m), max(0, y - m)
        cw, ch = min(W - cx, w + 2 * m), min(H - cy, h + 2 * m)
        ix, iy = x - cx, y - cy
        w, h = min(w, cw - ix - 1), min(h, ch - iy - 1)
        end = min(b["end"], 1e6)
        parts += [f"[{cur}]split=2[{tag}a{k}][{tag}b{k}]",
                  f"[{tag}b{k}]crop={cw}:{ch}:{cx}:{cy},delogo=x={ix}:y={iy}:w={w}:h={h}[{tag}c{k}]",
                  f"[{tag}a{k}][{tag}c{k}]overlay={cx}:{cy}:enable='between(t,{b['start']:.2f},{end:.2f})'[{tag}o{k}]"]
        cur = f"{tag}o{k}"
    return parts, cur


def caption_anchor(boxes):
    """Centre of a watermark that sits in the middle band of the picture: the captions are placed right over it."""
    for b in boxes:
        x, y, w, h = b["box"]
        if 0.22 * H < y + h / 2 < 0.85 * H and b["end"] - b["start"] > 0.8:
            return (x + w // 2, y + h // 2)
    return None


def build(job, out_dir):
    """job: video, voice, timeline, cta, body_end, end_len, hook, cover, brand (+ optional badge)
    -> {video, thumb, duration}."""
    work = WORK / "render"
    shutil.rmtree(work, ignore_errors=True)
    (work / "fonts").mkdir(parents=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = pick_font()
    cap_font = pick_font("VIDEO_CAPTION_FONT", VIDEO_FONT_DEFAULT)     # modern font for the spoken captions only
    shutil.copy(font, work / "fonts" / font.name)
    shutil.copy(cap_font, work / "fonts" / cap_font.name)
    meta = probe(job["video"])
    t_end, t_like, t_sub, T = end_times(job)
    stretch = float(job.get("video_stretch") or 1.0)
    try:
        wms = watermark.find(sample_frames(job["video"], meta, job.get("cover"), stretch, work))
    except Exception as e:  # noqa: BLE001
        log.warning("watermark search failed (%s) - continuing without it", str(e)[:150])
        wms = []
    anchor = caption_anchor(wms)
    (work / "captions.ass").write_text(make_ass(font, job, T, anchor, cap_font), encoding="utf-8")
    music, sfx = ensure_assets()
    parts, last = fit_chain(meta, job.get("cover"), stretch)
    patches, fallback = [], []
    for j, wm in enumerate(wms):                      # erase the watermark: small patch videos pasted over the main video
        try:
            patches.append(inpaint_patch(job["video"], meta, job.get("cover"), stretch, wm, work, j))
        except Exception as e:  # noqa: BLE001
            log.warning("inpainting failed (%s) - using the simpler delogo filter", str(e)[:150])
            fallback.append(wm)
    if fallback:
        wp, last = cover_filters(last, fallback)
        parts += wp
    P = len(patches)
    wm_in, wm_fx, prev = [], [], "bar"
    for j, pt in enumerate(patches):
        wm_in.append(("-itsoffset", f"{pt['start']:.3f}", "-i", abspath(pt["path"])))
        wm_fx.append(f"[{prev}][{5 + j}:v]overlay=x={pt['x']}:y={pt['y']}:enable='between(t,{pt['start']:.3f},{pt['end']:.3f})'[wm{j}]")
        prev = f"wm{j}"
    b_in, b_fx, cur = branding(prev, job, work, 5 + P)
    ec = make_endcard_assets(job["video"], work)
    # end card layers are looped pictures that start at t_end (-itsoffset) and fade / slide in
    e_files, e_fx, k = [("bg", ec["bg"])], [], 5 + P + len(b_in)
    if "logo" in ec:
        e_files.append(("logo", ec["logo"]))
    e_files += [("a", ec["btn_a"]), ("b", ec["btn_b"]), ("c", ec["btn_c"])]
    e_in, idx = [], {}
    for name, p in e_files:
        idx[name] = k + len(e_in)
        e_in.append(("-loop", "1", "-framerate", str(FPS), "-t", f"{job['end_len']:.3f}", "-itsoffset", f"{t_end:.3f}",
                     "-i", abspath(p)))
    bx, by = ec["pos"]
    t_btn, t_lg = t_end + 0.6, t_end + 0.2

    def slide(t0, y):                   # linear 80 px slide-up over 0.5 s (matches the \\move of the captions)
        return f"'{y}+(1-min(1,max(0,(t-{t0:.3f})/0.5)))*80'"

    e_fx.append(f"[{idx['bg']}:v]format=rgba,fade=t=in:st={t_end:.3f}:d=0.45:alpha=1[ebg]")
    e_fx.append(f"[{cur}][ebg]overlay=0:0[e0]")
    cur = "e0"
    if "logo" in ec:
        lx, ly = ec["logo_xy"]
        e_fx.append(f"[{idx['logo']}:v]format=rgba,fade=t=in:st={t_lg:.3f}:d=0.3:alpha=1[elg]")
        e_fx.append(f"[{cur}][elg]overlay=x={lx}:y={slide(t_lg, ly)}[e1]")
        cur = "e1"
    e_fx.append(f"[{idx['a']}:v]format=rgba,fade=t=in:st={t_btn:.3f}:d=0.3:alpha=1[ba]")
    e_fx.append(f"[{cur}][ba]overlay=x={bx}:y={slide(t_btn, by)}:enable='lt(t,{t_like:.3f})'[e2]")
    e_fx.append(f"[{idx['b']}:v]format=rgba[bb]")
    e_fx.append(f"[e2][bb]overlay=x={bx}:y={by}:enable='between(t,{t_like:.3f},{t_sub:.3f})'[e3]")
    e_fx.append(f"[{idx['c']}:v]format=rgba[bc]")
    e_fx.append(f"[e3][bc]overlay=x={bx}:y={by}:enable='gte(t,{t_sub:.3f})'[e4]")
    fc = parts + [
        f"[{last}]tpad=stop_mode=clone:stop_duration={max(0.0, T - meta['duration'] * stretch):.3f},format=yuv420p[t]",
        f"[t][1:v]overlay=x='-W+W*t/{T:.3f}':y=0:shortest=1[bar]",
        *wm_fx, *b_fx, *e_fx, f"[e4]ass=captions.ass:fontsdir=fonts[v]",
        "[2:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,highpass=f=80,"
        "equalizer=f=3200:t=q:w=1.0:g=3,acompressor=threshold=0.09:ratio=3:attack=5:release=120,volume=1.6,asplit=2[vo][vs]",
        f"[3:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=0:{T:.3f},asetpts=PTS-STARTPTS,"
        f"volume={MUSIC_VOL}[m0]",
        "[m0][vs]sidechaincompress=threshold=0.015:ratio=12:attack=15:release=450[md]",
        "[4:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[s1][s2]",
        "[s1]adelay=delays=330:all=1[d1]",
        f"[s2]adelay=delays={int((t_end + 0.62) * 1000)}:all=1[d2]",
        f"[vo][md][d1][d2]amix=inputs=4:duration=longest:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,"
        f"atrim=0:{T:.3f},afade=t=in:d=0.1,afade=t=out:st={T - 0.5:.3f}:d=0.5[a]"]
    out = out_dir / "dubbed.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", abspath(job["video"]),
         "-f", "lavfi", "-i", f"color=c=0xFFC400:s={W}x12:r={FPS}:d={T:.3f}", "-i", abspath(job["voice"]),
         "-stream_loop", "-1", "-i", abspath(music), "-i", abspath(sfx), *[x for grp in wm_in for x in grp],
         *[x for p in b_in for x in ("-i", p)],
         *[x for grp in e_in for x in grp],
         "-filter_complex", ";".join(fc), "-map", "[v]", "-map", "[a]", "-t", f"{T:.3f}", "-c:v", "libx264",
         "-preset", PRESET, "-crf", CRF, "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(FPS),
         "-x264-params", "aq-mode=3:deblock=-1,-1", "-c:a", "aac",
         "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", abspath(out)], cwd=work)
    thumb = make_thumbnail(job, font, work, out_dir / "thumbnail.jpg", wms)
    info = probe(out)
    log.info("final video %.1f s %dx%d", info["duration"], info["width"], info["height"])
    return {"video": str(out), "thumb": str(thumb), "duration": info["duration"]}
