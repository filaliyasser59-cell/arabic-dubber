"""Step 5: Arabic karaoke captions (ASS/libass), hook, end card, music with ducking, loudnorm -> MP4."""
import glob
import os
import random
import re
import shutil
from pathlib import Path

import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from utils import ASSETS, ROOT, WORK, log, probe, run

W, H, FPS = 1080, 1920, 30
END_LEN = 2.6
GOLD, WHITE, DARK = "&H0000C4FF", "&H00FFFFFF", "&H00221009"
CAP_Y = int(os.getenv("CAPTION_Y", "1290"))
MUSIC_VOL = float(os.getenv("MUSIC_VOLUME", "0.30"))
PRESET = os.getenv("X264_PRESET", "medium")
RLM = "\u200f"
LOGO_FILE = ROOT / "logo.png"
LOGO_POS = (0.917, 0.057, 0.13)
PUNCT = "\u060c,.\u061f?!:\u061b"
# Almarai (modern, clean) with Tajawal fallback
FONT_URLS = ["https://github.com/google/fonts/raw/main/ofl/almarai/Almarai-ExtraBold.ttf",
             "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-ExtraBold.ttf",
             "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-Bold.ttf"]


# ---------------------------------------------------------------- font
def _loadable(p):
    try:
        ImageFont.truetype(str(p), 20)
        return True
    except OSError:
        return False


def pick_font():
    fd = ASSETS / "fonts"
    fd.mkdir(parents=True, exist_ok=True)
    for url in FONT_URLS:
        p = fd / url.rsplit("/", 1)[1]
        if not p.exists():
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                p.write_bytes(r.content)
            except Exception as e:  # noqa: BLE001
                log.warning("font download failed (%s)", str(e)[:100])
                continue
        if _loadable(p):
            return p
    for pat in ("/usr/share/fonts/**/NotoKufiArabic*", "/usr/share/fonts/**/NotoSansArabic*Bold*",
                "/usr/share/fonts/**/DejaVuSans-Bold.ttf"):
        for g in sorted(glob.glob(pat, recursive=True)):
            if _loadable(g):
                return Path(g)
    raise RuntimeError("no Arabic-capable font found")


def font_names(path):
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


def caption_events(timeline, max_words=4):
    ev = []
    for seg in timeline:
        words = clean(seg["text"]).split()
        if not words:
            continue
        wts = [len(w) + 1 + (4 if w[-1] in PUNCT else 0) for w in words]
        t, spans = seg["start"], []
        for wt in wts:
            d = (seg["end"] - seg["start"]) * wt / sum(wts)
            spans.append((t, t + d))
            t += d
        clauses, cur = [], []
        for k, w in enumerate(words):
            cur.append(k)
            if w[-1] in PUNCT:
                clauses.append(cur)
                cur = []
        if cur:
            clauses.append(cur)
        for cl in clauses:
            parts = -(-len(cl) // max_words)
            base, extra = divmod(len(cl), parts)
            i = 0
            for p in range(parts):
                ch = cl[i:i + base + (1 if p < extra else 0)]
                i += len(ch)
                ev.append((spans[ch[0]][0], spans[ch[-1]][1],
                           [(words[k], spans[k][1] - spans[k][0]) for k in ch]))
    return ev


def ass_header(font):
    fn, b = font_names(font)

    def st(name, size, c1, c2, outc, back, border, outline, shadow, align, mh=80, mv=60, enc=178):
        # enc=178 forces Arabic encoding -> enables RTL handling in libass
        return (f"Style: {name},{fn},{size},{c1},{c2},{outc},{back},{b},0,0,0,100,100,0,0,{border},{outline},"
                f"{shadow},{align},{mh},{mh},{mv},{enc}")

    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        st("Cap", 84, GOLD, WHITE, DARK, "&H80000000", 1, 8, 3, 2, 90),
        st("Hook", 118, WHITE, WHITE, DARK, "&H80000000", 1, 10, 4, 5),
        st("End", 100, WHITE, WHITE, DARK, "&H80000000", 1, 9, 3, 5),
        st("Brand", 44, WHITE, WHITE, DARK, "&H80000000", 1, 5, 0, 9, 0, 0),
        "", "[Events]", "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text"])


def dlg(start, end, style, text, layer=0):
    return f"Dialogue: {layer},{ass_time(start)},{ass_time(end)},{style},,0,0,0,,{text}"


def brand_line(job, T):
    if not job.get("brand"):
        return ""
    if job.get("stamp"):
        pw, ph, px, py = stamp_geom(job["stamp"])
        bx = px + ph + (pw - ph) // 2 if LOGO_FILE.exists() else px + pw // 2
        return dlg(0, T, "Brand", f"{{\\an5\\q2\\pos({bx},{py + ph // 2})\\fs40}}{RLM}{clean(job['brand'])}", 5)
    return dlg(0, T, "Brand", f"{{\\an9\\q2\\pos(1032,215)}}{RLM}{clean(job['brand'])}", 3)


def make_ass(font, job, T):
    out = [ass_header(font)]
    for s, e, words in caption_events(job["timeline"]):
        # RLM before each karaoke block keeps libass's bidi context RTL across \k tags
        karaoke = "".join(f"{{\\k{max(1, round(d * 100))}}}{RLM}{w} " for w, d in words).strip()
        out.append(dlg(s, e, "Cap",
                       f"{{\\an2\\q2\\pos(540,{CAP_Y})\\fad(40,40)\\fscx88\\fscy88\\t(0,130,\\fscx100\\fscy100)}}"
                       f"{RLM}{karaoke}", 1))
    out.append(dlg(0.2, 2.9, "Hook",
                   f"{{\\an5\\q2\\pos(540,520)\\fad(150,300)\\fscx70\\fscy70\\t(0,200,\\fscx100\\fscy100)}}"
                   f"{RLM}{clean(job['hook'])}", 2))
    # ❌ No badge anymore
    out.append(brand_line(job, T))
    t0 = T - END_LEN + 0.2
    out.append(dlg(t0, T, "End", f"{{\\an5\\q2\\pos(540,850)\\fad(250,0)}}{RLM}{clean(job['end_text'])}", 4))
    return "\n".join(out) + "\n"


def make_thumb_ass(font, job):
    return "\n".join([ass_header(font),
                      dlg(0, 5, "Hook", f"{{\\an5\\q2\\pos(540,520)\\fs132}}{RLM}{clean(job['hook'])}", 1),
                      # ❌ No badge anymore
                      brand_line(job, 5)]) + "\n"
