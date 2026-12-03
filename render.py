"""Step 5: Arabic karaoke captions (ASS/libass), hook, end card, music with ducking, loudnorm -> MP4."""
import glob
import os
import random
import re
import shutil
from pathlib import Path

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from utils import ASSETS, ROOT, WORK, log, probe, run

W, H, FPS = 1080, 1920, 30
END_LEN = 2.6                                   # end card length (s)
GOLD, WHITE, DARK = "&H0000C4FF", "&H00FFFFFF", "&H00221009"      # ASS colours are &HAABBGGRR
CAP_Y = int(os.getenv("CAPTION_Y", "1290"))     # caption baseline (px from the top)
MUSIC_VOL = float(os.getenv("MUSIC_VOLUME", "0.30"))
PRESET = os.getenv("X264_PRESET", "medium")
RLM = "\u200f"                                  # right-to-left mark: keeps punctuation (! ، .) on the correct side
LOGO_FILE = ROOT / "logo.png"                   # your channel logo (put it in the repo root)
LOGO_POS = (0.917, 0.057, 0.13)                 # avatar centre x, centre y (fractions) and diameter (fraction of width)
PUNCT = "\u060c,.\u061f?!:\u061b"
FONT_URLS = [u for u in [os.getenv("CAPTION_FONT_URL", "").strip()] if u] + [      # first one that downloads wins
    "https://github.com/google/fonts/raw/main/ofl/almarai/Almarai-ExtraBold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/almarai/Almarai-Bold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-ExtraBold.ttf",
    "https://github.com/google/fonts/raw/main/ofl/tajawal/Tajawal-Bold.ttf"]
CAP_FS, CAP_MAX_WORDS, CAP_MAX_LETTERS = 84, 4, 24      # caption font size, words and letters allowed in one caption


# ---------------------------------------------------------------- font
def _loadable(p):
    try:
        ImageFont.truetype(str(p), 20)
        return True
    except OSError:
        return False


def pick_font():
    """Almarai ExtraBold (downloaded once; Tajawal as a fallback), else any Arabic-capable system font."""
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
    """Arabic text that always reads right-to-left: the closing RLM keeps the final ! ? . or ، on the LEFT end."""
    return RLM + clean(text) + RLM


def caption_events(timeline, max_words=CAP_MAX_WORDS, max_letters=CAP_MAX_LETTERS):
    """[(start, end, [(word, seconds)])]: balanced chunks that end at punctuation, at most `max_words` words and
    `max_letters` letters (so a caption always fits on ONE line); each word's time is proportional to its length."""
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
            letters = sum(len(words[k]) for k in cl)
            parts = min(len(cl), max(-(-len(cl) // max_words), -(-letters // max_letters)))
            base, extra = divmod(len(cl), parts)
            i = 0
            for p in range(parts):
                ch = cl[i:i + base + (1 if p < extra else 0)]
                i += len(ch)
                ev.append((spans[ch[0]][0], spans[ch[-1]][1], [(words[k], spans[k][1] - spans[k][0]) for k in ch]))
    return ev


def caption_size(words):
    """Font size that keeps the whole caption inside the screen (about 0.52 em per Arabic letter)."""
    letters = sum(len(w) for w, _ in words)
    need = letters * 0.52 + (len(words) - 1) * 0.25
    return int(max(60, min(CAP_FS, 960 / max(need, 1))))


def runs_visual(font, work):
    """True when libass lays the colour-tagged parts of one line out left-to-right in the order they are written
    (this is the case with the FFmpeg/libass shipped in Ubuntu, and it is what made the captions come out reversed).
    Measured once with a one-frame test render, so it keeps working if a newer libass fixes the behaviour.
    Override with CAPTION_RUNS=visual|logical."""
    mode = os.getenv("CAPTION_RUNS", "auto").lower()
    if mode in ("visual", "logical"):
        return mode == "visual"
    try:
        probe_line = (f"{{\\an5\\pos({W // 2},{H // 2})\\1c&H0000C4FF&}}\u0648\u0627\u062d\u062f{RLM} "
                      f"{{\\1c&H00FFFFFF&}}\u0627\u062b\u0646\u0627\u0646{RLM}")
        (work / "probe.ass").write_text(ass_header(font) + "\n" + dlg(0, 2, "Cap", probe_line, 1) + "\n", encoding="utf-8")
        run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-f", "lavfi", "-i", f"color=c=black:s={W}x{H}:r=1:d=1",
             "-vf", "ass=probe.ass:fontsdir=fonts", "-frames:v", "1", "probe.png"], cwd=work)
        im = np.asarray(Image.open(work / "probe.png").convert("RGB")).astype(int)
        r, g, b = im[..., 0], im[..., 1], im[..., 2]
        gold, white = (r > 230) & (g > 165) & (g < 215) & (b < 60), (r > 245) & (g > 245) & (b > 245)
        if not gold.any() or not white.any():
            raise RuntimeError("probe text not visible")
        left_to_right = np.nonzero(gold)[1].mean() < np.nonzero(white)[1].mean()   # first word drawn on the left?
        log.info("captions: libass places coloured parts %s", "left-to-right (visual order)" if left_to_right
                 else "in reading order (logical order)")
        return bool(left_to_right)
    except Exception as e:  # noqa: BLE001
        log.warning("caption order probe failed (%s) - assuming the Ubuntu libass behaviour", str(e)[:120])
        return True


def karaoke(words, visual):
    """Karaoke line: every word turns gold exactly when it is spoken. Arabic is read right-to-left, so the first
    word sits on the right and the gold sweeps to the left. Each word is its own part and carries its own RLM, so the
    punctuation stays on the left of its word; when libass lays parts out left-to-right they are written reversed."""
    runs, t = [], 0.0
    for w, d in words:
        a, b = int(t * 1000), int(t * 1000) + 70
        runs.append(f"{{\\1c{WHITE}&\\t({a},{b},\\1c{GOLD}&)}}{w}{RLM} ")
        t += d
    if visual:
        runs.reverse()
    return RLM + "".join(runs).rstrip()


def ass_header(font):
    fn, b = font_names(font)

    def st(name, size, c1, c2, outc, back, border, outline, shadow, align, mh=80, mv=60):
        return (f"Style: {name},{fn},{size},{c1},{c2},{outc},{back},{b},0,0,0,100,100,0,0,{border},{outline},"
                f"{shadow},{align},{mh},{mh},{mv},1")
    return "\n".join([
        "[Script Info]", "ScriptType: v4.00+", f"PlayResX: {W}", f"PlayResY: {H}", "WrapStyle: 0",
        "ScaledBorderAndShadow: yes", "", "[V4+ Styles]",
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, "
        "Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, "
        "MarginR, MarginV, Encoding",
        st("Cap", CAP_FS, GOLD, WHITE, DARK, "&H80000000", 1, 8, 3, 2, 90),
        st("Hook", 118, WHITE, WHITE, DARK, "&H80000000", 1, 10, 4, 5),
        st("Badge", 58, DARK, DARK, GOLD, "&H00000000", 3, 16, 0, 7, 0, 0),
        st("End", 100, WHITE, WHITE, DARK, "&H80000000", 1, 9, 3, 5),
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
    return dlg(0, T, "Brand", f"{{\\an9\\pos(1032,215)}}{clean(job['brand'])}", 3)


def badge_line(job, T):
    """Optional badge (set BADGE_TEXT to bring it back). Off by default."""
    if not job.get("badge"):
        return ""
    return dlg(0, T, "Badge", f"{{\\an7\\pos(48,150)}}{rtl(job['badge'])}", 3)


def make_ass(font, job, T, visual=True):
    out = [ass_header(font)]
    for s, e, words in caption_events(job["timeline"]):
        out.append(dlg(s, e, "Cap", f"{{\\an2\\pos(540,{CAP_Y})\\q2\\fs{caption_size(words)}\\fad(40,40)"
                                    f"\\fscx88\\fscy88\\t(0,130,\\fscx100\\fscy100)}}{karaoke(words, visual)}", 1))
    out.append(dlg(0.2, 2.9, "Hook", f"{{\\an5\\pos(540,520)\\fad(150,300)\\fscx70\\fscy70\\t(0,200,\\fscx100\\fscy100)}}"
                                      f"{rtl(job['hook'])}", 2))
    out.append(badge_line(job, T))
    out.append(brand_line(job, T))
    t0 = T - END_LEN + 0.2
    out.append(dlg(t0, T, "End", f"{{\\an5\\pos(540,850)\\fad(250,0)}}{rtl(job['end_text'])}", 4))
    return "\n".join(x for x in out if x) + "\n"


def make_thumb_ass(font, job):
    return "\n".join(x for x in [ass_header(font),
                                 dlg(0, 5, "Hook", f"{{\\an5\\pos(540,520)\\fs132}}{rtl(job['hook'])}", 1),
                                 badge_line(job, 5), brand_line(job, 5)] if x) + "\n"


# ---------------------------------------------------------------- audio assets (self-made = royalty free)
def make_music(path, secs=32):
    """Calm 100 BPM pulse + Am-F-C-G pad synthesised by FFmpeg (no licence issues)."""
    root = "if(lt(mod(t,16),4),55,if(lt(mod(t,16),8),43.65,if(lt(mod(t,16),12),65.41,49)))"
    env = "sin(PI*mod(t,4)/4)"
    expr = ("0.30*sin(2*PI*(50*mod(t,0.6)+3.75*(1-exp(-40*mod(t,0.6)))))*exp(-9*mod(t,0.6))"
            "+0.04*(random(0)*2-1)*exp(-70*mod(t+0.3,0.6))"
            f"+0.20*sin(2*PI*{root}*t)*{env}+0.09*(sin(2*PI*{root}*2*t)+0.7*sin(2*PI*{root}*3*t))*{env}")
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", f"aevalsrc=exprs='{expr}':s=48000:d={secs}",
         "-af", "lowpass=f=9000,pan=stereo|c0=c0|c1=c0,alimiter=limit=0.9", path])


def make_sfx(path):
    """Whoosh + low boom for the hook and the end card."""
    run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "anoisesrc=d=0.7:c=pink:r=48000:a=0.8",
         "-f", "lavfi", "-i", "aevalsrc=exprs='0.9*sin(2*PI*(40*t+8.57*(1-exp(-14*t))))*exp(-5*t)':s=48000:d=0.7",
         "-filter_complex", "[0:a]highpass=f=250,lowpass=f=6500,afade=t=in:d=0.3,afade=t=out:st=0.3:d=0.4[n];"
         "[1:a]adelay=delays=250:all=1[b];[n][b]amix=inputs=2:duration=longest:normalize=0,volume=0.9,"
         "pan=stereo|c0=c0|c1=c0[a]", "-map", "[a]", "-ar", "48000", path])


def ensure_assets():
    """(music, sfx). Put your own royalty-free mp3 files in assets/music/ to replace the generated music."""
    ASSETS.mkdir(exist_ok=True)
    mine = [str(p) for p in sorted((ASSETS / "music").glob("*")) if p.suffix.lower() in (".mp3", ".m4a", ".wav", ".ogg")]
    music = random.choice(mine) if mine else str(ASSETS / "generated_music.wav")
    sfx = str(ASSETS / "whoosh.wav")
    if not mine and not os.path.exists(music):
        make_music(music)
    if not os.path.exists(sfx):
        make_sfx(sfx)
    return music, sfx


# ---------------------------------------------------------------- video
def make_avatar(src, out, d):
    """Round channel avatar from logo.png: tight crop around the drawing, gold ring, soft shadow. Returns its size."""
    im = Image.open(src).convert("RGB")
    box = im.convert("L").point(lambda p: 255 if p < 200 else 0).getbbox() or (0, 0, im.width, im.height)
    half = max(box[2] - box[0], box[3] - box[1]) // 2 + int(0.10 * max(box[2] - box[0], box[3] - box[1]))
    cx, cy = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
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
    if has_logo:
        cx, cy, dia = job.get("logo_pos") or LOGO_POS
        aw, ah = make_avatar(LOGO_FILE, work / "avatar.png", int(dia * W))
        ai = add(work / "avatar.png")
        fx.append(f"[{cur}][{ai}:v]overlay=x={int(cx * W - aw / 2)}:y={int(cy * H - ah / 2)}[lg]")
        cur = "lg"
    return ins, fx, cur


def fit_chain(meta, cover):
    """Filter parts that turn any source into 1080x1920 (blurred background for non-vertical videos) and blur
    the band `cover` = (y0, y1) (fractions of the height) where the original Hindi captions are burned in."""
    if meta["height"] >= 1.5 * meta["width"]:
        parts = [f"[0:v]fps={FPS},scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H}[fit]"]
    else:
        parts = [f"[0:v]fps={FPS},split=2[a][b]",
                 f"[a]scale=270:480:force_original_aspect_ratio=increase,crop=270:480,gblur=sigma=5,"
                 f"scale={W}:{H}:flags=bicubic,eq=brightness=-0.12:saturation=1.15[bg]",
                 f"[b]scale={W}:1500:force_original_aspect_ratio=decrease[fg]",
                 "[bg][fg]overlay=(W-w)/2:(H-h)/2[fit]"]
    last = "fit"
    if cover:
        y0, y1 = int(cover[0] * H), int(cover[1] * H)
        parts += ["[fit]split=2[p][q]", f"[q]crop={W}:{y1 - y0}:0:{y0},boxblur=40:4,eq=brightness=-0.3[blur]",
                  f"[p][blur]overlay=0:{y0}[cov]"]
        last = "cov"
    return parts, last


def build(job, out_dir):
    """job: video, voice, voice_end, timeline, hook, end_text, cover, brand (+ optional badge) -> {video, thumb, duration}."""
    work = WORK / "render"
    shutil.rmtree(work, ignore_errors=True)
    (work / "fonts").mkdir(parents=True)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    font = pick_font()
    shutil.copy(font, work / "fonts" / font.name)
    meta = probe(job["video"])
    T = max(meta["duration"], job["voice_end"] + 0.3) + END_LEN
    (work / "captions.ass").write_text(make_ass(font, job, T, runs_visual(font, work)), encoding="utf-8")
    (work / "thumb.ass").write_text(make_thumb_ass(font, job), encoding="utf-8")
    music, sfx = ensure_assets()
    parts, last = fit_chain(meta, job.get("cover"))
    t_end = T - END_LEN
    b_in, b_fx, cur = branding("dim", job, work, 5)
    fc = parts + [
        f"[{last}]tpad=stop_mode=clone:stop_duration={T - meta['duration']:.3f},format=yuv420p[t]",
        f"[t][1:v]overlay=x='-W+W*t/{T:.3f}':y=0:shortest=1[bar]",
        f"[bar]drawbox=x=0:y=0:w=iw:h=ih:color=black@0.55:t=fill:enable='between(t,{t_end:.3f},{T:.3f})'[dim]",
        *b_fx, f"[{cur}]ass=captions.ass:fontsdir=fonts[v]",
        "[2:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,highpass=f=70,"
        "acompressor=threshold=0.09:ratio=3:attack=5:release=120,asplit=2[vo][vs]",
        f"[3:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,atrim=0:{T:.3f},asetpts=PTS-STARTPTS,"
        f"volume={MUSIC_VOL}[m0]",
        "[m0][vs]sidechaincompress=threshold=0.015:ratio=12:attack=15:release=450[md]",
        "[4:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo,asplit=2[s1][s2]",
        "[s1]adelay=delays=150:all=1[d1]",
        f"[s2]adelay=delays={int((t_end + 0.15) * 1000)}:all=1[d2]",
        f"[vo][md][d1][d2]amix=inputs=4:duration=longest:normalize=0,loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000,"
        f"atrim=0:{T:.3f},afade=t=in:d=0.1,afade=t=out:st={T - 0.5:.3f}:d=0.5[a]"]
    out = out_dir / "dubbed.mp4"
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-i", abspath(job["video"]),
         "-f", "lavfi", "-i", f"color=c=0xFFC400:s={W}x12:r={FPS}:d={T:.3f}", "-i", abspath(job["voice"]),
         "-stream_loop", "-1", "-i", abspath(music), "-i", abspath(sfx), *[x for p in b_in for x in ("-i", p)],
         "-filter_complex", ";".join(fc), "-map", "[v]", "-map", "[a]", "-t", f"{T:.3f}", "-c:v", "libx264",
         "-preset", PRESET, "-crf", "19", "-profile:v", "high", "-pix_fmt", "yuv420p", "-r", str(FPS), "-c:a", "aac",
         "-b:a", "192k", "-ar", "48000", "-ac", "2", "-movflags", "+faststart", abspath(out)], cwd=work)
    thumb = out_dir / "thumbnail.jpg"
    parts, last = fit_chain(meta, job.get("cover"))
    t_in, t_fx, cur = branding("th", job, work, 1)
    th_fc = parts + [f"[{last}]eq=brightness=-0.12,drawbox=x=0:y=0:w=iw:h=ih*0.5:color=black@0.35:t=fill[th]", *t_fx,
                     f"[{cur}]ass=thumb.ass:fontsdir=fonts[v]"]
    run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-ss", f"{min(meta['duration'] * 0.35, meta['duration'] - 0.2):.2f}",
         "-i", abspath(job["video"]), *[x for p in t_in for x in ("-i", p)], "-filter_complex", ";".join(th_fc),
         "-map", "[v]", "-frames:v", "1", "-q:v", "2", abspath(thumb)], cwd=work)
    info = probe(out)
    log.info("final video %.1f s %dx%d", info["duration"], info["width"], info["height"])
    return {"video": str(out), "thumb": str(thumb), "duration": info["duration"]}
