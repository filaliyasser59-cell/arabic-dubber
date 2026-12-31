"""Step 4: Arabic voice-over.

Voice engines (TTS_PROVIDER=auto|gemini|groq|edge; auto = the first one that has a key, in this order):
  gemini - Google Gemini TTS (very human, understands the sentence so it reads words like "أُسود" correctly, can be told
         how to speak). Free: about 10 requests/day per model; ONE request = the whole video.
  groq - Groq "Orpheus Arabic" (human-sounding, free tier, uses your GROQ_API_KEY). Free limits: 10 requests/minute,
         100 requests and ~3,600 characters per day, so the calls are paced and the script length is calibrated.
  edge - Microsoft edge-tts (free, unlimited, but more robotic). Automatic fallback when Groq fails or is out of quota.

The whole script is spoken as ONE continuous narration that starts at the first second and ends at the last second of
the video (speed adjusted a little; the video itself is slowed by at most 12 % in the rare case the script is too long
- it is never frozen). After the video ends a separate "like + subscribe" line is spoken over the end card."""
import asyncio
import difflib
import os
import re
import subprocess
import time
import wave
from pathlib import Path

import numpy as np
import requests

from utils import log, retry, run

SR = 48000
PROVIDER = os.getenv("TTS_PROVIDER", "auto").lower()
GEMINI_VOICE = os.getenv("GEMINI_TTS_VOICE", "Fenrir")     # Puck (upbeat), Fenrir (excitable), Charon, Orus, Kore, Zephyr...
GEMINI_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_TTS_MODELS", "gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts,gemini-3.1-flash-tts-preview,"
    "gemini-2.5-flash-preview-tts").split(",") if m.strip()]    # each model has its own free daily quota: they are tried in order
GEMINI_STYLE = os.getenv("GEMINI_TTS_STYLE", "")         # OFF by default: an instruction in the text gets READ ALOUD by the voice
GEMINI_CPS = float(os.getenv("GEMINI_CPS", "14"))        # first-run guess of its speed (characters/second); learned afterwards
GROQ_MODEL = os.getenv("GROQ_TTS_MODEL", "canopylabs/orpheus-arabic-saudi")
GROQ_VOICE = os.getenv("GROQ_TTS_VOICE", "abdullah")     # abdullah, fahad, sultan (male) | lulwa, noura, aisha (female)
GROQ_INTERVAL = float(os.getenv("GROQ_TTS_INTERVAL", "6.5"))   # seconds between Groq calls (limit: 10 per minute)
VOICE = os.getenv("TTS_VOICE", "ar-SA-HamedNeural")      # edge-tts voice: ar-EG-ShakirNeural, ar-AE-HamdanNeural...
TTS_RATE = os.getenv("TTS_RATE", "+8%")                  # edge-tts base speed
MAX_TEMPO = float(os.getenv("MAX_TEMPO", "1.30"))        # never speed the voice up more than this
MIN_TEMPO = float(os.getenv("MIN_TEMPO", "1.0"))         # never slow it down (an energetic voice); pauses fill the rest
MAX_STRETCH = float(os.getenv("MAX_STRETCH", "1.12"))    # the video may be slowed by at most 12 % (instead of freezing)
START = 0.35                                             # first word starts here (s)
MIN_GAP, MAX_GAP = 0.12, 1.30                            # pause between two sentences (s)
END_MIN = float(os.getenv("END_MIN", "3.8"))                                            # shortest end card (s)
PROBE = "هل تعلم أن في أعماق المحيط مخلوقات غريبة لم يكتشفها أحد من قبل، وأن بعضها يعيش مئات السنين؟"
_last_groq = [0.0]


# ---------------------------------------------------------------- audio helpers
def load_pcm(path):
    """Decode any audio file to mono float32 at 48 kHz."""
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-af", "aresample=48000", "-ac", "1", "-f", "s16le", "-"]).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def trim_silence(x, thr=0.01, keep=0.04):
    idx = np.flatnonzero(np.abs(x) > thr)
    if len(idx) == 0:
        return x
    k = int(keep * SR)
    return x[max(0, idx[0] - k):idx[-1] + k]


def change_tempo(x, tempo):
    """Speed up / slow down without changing the pitch."""
    if abs(tempo - 1.0) <= 0.01:
        return x
    pcm = (np.clip(x, -1, 1) * 32767).astype(np.int16).tobytes()
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-",
                        "-af", f"atempo={tempo:.4f}", "-f", "s16le", "-"], input=pcm, capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


# ---------------------------------------------------------------- voice engines
def _split200(text, limit=190):
    """Groq accepts at most 200 characters per request: cut longer sentences at word boundaries."""
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for w in text.split(" "):
        if cur and len(cur) + 1 + len(w) > limit:
            parts.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return parts + [cur]


def _groq_one(text, out):
    for attempt in range(6):
        wait = GROQ_INTERVAL - (time.time() - _last_groq[0])
        if wait > 0:
            time.sleep(wait)
        _last_groq[0] = time.time()
        r = requests.post("https://api.groq.com/openai/v1/audio/speech", timeout=120,
                          headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                          json={"model": GROQ_MODEL, "voice": GROQ_VOICE, "input": text, "response_format": "wav"})
        if r.status_code == 429:
            if "per day" in r.text.lower():
                raise RuntimeError("Groq TTS daily quota is used up")
            try:
                ra = float(r.headers.get("retry-after") or 12)
            except ValueError:
                ra = 12
            log.warning("Groq TTS rate limit - waiting %.0f s", ra)
            time.sleep(min(70, ra + 1))
            continue
        if r.status_code >= 500:
            time.sleep(4 * (attempt + 1))
            continue
        if r.status_code in (400, 403, 404):
            raise RuntimeError(f"Groq TTS refused the request ({r.status_code}): {r.text[:200]} - open "
                               "console.groq.com/playground?model=canopylabs/orpheus-arabic-saudi once and accept the terms")
        r.raise_for_status()
        out.write_bytes(r.content)
        if out.stat().st_size < 1000:
            raise RuntimeError("empty Groq audio")
        return
    raise RuntimeError("Groq TTS kept failing")


def _edge(text, out):
    def _go(_attempt):
        import edge_tts
        asyncio.run(edge_tts.Communicate(text, VOICE, rate=TTS_RATE).save(str(out)))
        if not out.exists() or out.stat().st_size < 500:
            raise RuntimeError("empty edge-tts audio")
    try:
        retry(_go, attempts=3, delays=(2, 5, 10), what="edge-tts")
    except Exception as e:  # noqa: BLE001
        log.warning("edge-tts failed (%s) - falling back to gTTS", str(e)[:120])
        from gtts import gTTS
        gTTS(text=text, lang="ar").save(str(out))


def gemini_key():
    """GEMINI_API_KEY, or the LLM key when the LLM is Gemini too (then one key does everything)."""
    if os.getenv("GEMINI_API_KEY"):
        return os.environ["GEMINI_API_KEY"]
    if "generativelanguage" in os.getenv("LLM_BASE_URL", "") and os.getenv("LLM_API_KEY"):
        return os.environ["LLM_API_KEY"]
    return ""


def _raw_pcm(data, rate):
    p = subprocess.run(["ffmpeg", "-v", "error", "-f", "s16le", "-ar", str(rate), "-ac", "1", "-i", "-", "-af",
                        "aresample=48000", "-f", "s16le", "-"], input=data, capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _gemini_pcm(text, work):
    """One Gemini TTS request -> 48 kHz mono float32. Tries each model (every model has its own free daily quota)."""
    import base64
    import re
    last = "no model tried"
    for model in GEMINI_MODELS:
        daily = False
        for styled in ((True, False) if GEMINI_STYLE else (False,)):
            if daily:
                break
            part = {"text": text}                  # NEVER put instructions into the text: the engine reads everything aloud
            if styled:
                part["speech_metadata"] = {"style": GEMINI_STYLE}      # the supported way to set the style (3.8 models)
            body = {"contents": [{"role": "user", "parts": [part]}],
                    "generationConfig": {"responseModalities": ["AUDIO"], "speechConfig": {
                        "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": GEMINI_VOICE}}}}}
            for attempt in range(4):
                r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                                  headers={"x-goog-api-key": gemini_key()}, json=body, timeout=240)
                if r.status_code == 429:
                    if re.search(r"per ?day|PerDay", r.text):
                        last = f"{model}: daily free quota used up"
                        daily = True
                        break
                    m = re.search(r"retry in ([\d.]+)s|\"retryDelay\": \"(\d+)", r.text)
                    wait = float(next((g for g in (m.groups() if m else ()) if g), 25))
                    log.warning("Gemini TTS rate limit - waiting %.0f s", wait)
                    time.sleep(min(70, wait + 2))
                    continue
                if r.status_code >= 500:
                    time.sleep(5 * (attempt + 1))
                    continue
                if r.status_code != 200:
                    last = f"{model}: HTTP {r.status_code} {r.text[:160]}"
                    break
                try:
                    part = next(p for p in r.json()["candidates"][0]["content"]["parts"]
                                if p.get("inlineData") or p.get("inline_data"))
                    blob = part.get("inlineData") or part.get("inline_data")
                    data = base64.b64decode(blob["data"])
                    mime = blob.get("mimeType") or blob.get("mime_type") or ""
                except (KeyError, StopIteration, IndexError, TypeError):
                    last = f"{model}: no audio in the answer ({r.text[:120]})"
                    break
                if data[:4] == b"RIFF":
                    f = work / "gemini_tts.wav"
                    f.write_bytes(data)
                    pcm = load_pcm(f)
                else:
                    rate = re.search(r"rate=(\d+)", mime)
                    pcm = _raw_pcm(data, int(rate.group(1)) if rate else 24000)
                if len(pcm) / SR < max(1.5, len(text) / 40):
                    last = f"{model}: audio far too short"
                    break
                return pcm
    raise RuntimeError("Gemini TTS failed - " + last)


def _trim(x, thr=0.01, keep=0.04):
    """trim_silence that also returns how many samples were removed at the start."""
    idx = np.flatnonzero(np.abs(x) > thr)
    if len(idx) == 0:
        return x, 0
    k = int(keep * SR)
    a, b = max(0, idx[0] - k), idx[-1] + k
    return x[a:b], a


def _key(w):
    """Spelling-insensitive form of an Arabic word, to compare the script with what Whisper heard."""
    w = re.sub("[\u064B-\u0652\u0640\u0670]", "", w).translate(str.maketrans("أإآىةؤئ", "ااايهوي"))
    return re.sub("[^\u0621-\u064A]", "", w)


def whisper_word_dicts(pcm, work):
    """Word timestamps of an Arabic narration (Groq Whisper): [{"word", "start", "end"}]."""
    wav = work / "align.wav"
    p = subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "s16le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ar", "16000",
                        str(wav)], input=(np.clip(pcm, -1, 1) * 32767).astype(np.int16).tobytes(), capture_output=True)
    if p.returncode:
        raise RuntimeError("could not prepare the audio for alignment")
    with open(wav, "rb") as f:
        r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions", timeout=180,
                          headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]}, files={"file": ("a.wav", f, "audio/wav")},
                          data=[("model", "whisper-large-v3"), ("language", "ar"), ("response_format", "verbose_json"),
                                ("timestamp_granularities[]", "word"), ("temperature", "0")])
    r.raise_for_status()
    words = r.json().get("words") or []
    if not words:
        raise RuntimeError("Whisper returned no word timestamps")
    return words


def align_clips(pcm, texts, work):
    """Cut ONE narration into one clip per text using the REAL word times heard by Whisper, so
    (1) anything spoken before the script (e.g. an instruction the engine read aloud) is dropped,
    (2) sentence boundaries are exact, (3) every word has its true time for the captions.
    Returns (clips, words, heard_share) - words[k] = [(word, t_start, t_end)] relative to clip k; heard_share = share of the
    script words Whisper recognised in the audio (a measure of how correctly the voice read the script)."""
    heard = whisper_word_dicts(pcm, work)
    toks = [t.split() for t in texts]
    flat = [(k, w) for k, ws in enumerate(toks) for w in ws]
    A = [_key(w) for _, w in flat]
    B = [_key(x["word"]) for x in heard]
    ts, te = [None] * len(A), [None] * len(A)
    for i, j, n in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        for q in range(n):
            ts[i + q], te[i + q] = float(heard[j + q]["start"]), float(heard[j + q]["end"])
    ok = [i for i, v in enumerate(ts) if v is not None]
    if len(ok) < 0.5 * len(A):
        raise RuntimeError(f"only {len(ok)}/{len(A)} words matched the audio")
    idx = np.arange(len(A))
    ts = np.interp(idx, ok, [ts[i] for i in ok])
    te = np.maximum(np.interp(idx, ok, [te[i] for i in ok]), ts + 0.05)
    first, last, pos = [], [], 0
    for ws in toks:
        first.append(pos)
        pos += len(ws)
        last.append(pos - 1)
    total = len(pcm) / SR
    lead = max(0.0, ts[first[0]] - 0.2)
    if lead > 0.6:
        log.warning("dropped %.1f s of unexpected speech before the script", lead)
    cuts = [lead] + [float((te[last[k]] + ts[first[k + 1]]) / 2) for k in range(len(texts) - 1)] + [min(total, float(te[last[-1]]) + 0.4)]
    clips, words = [], []
    for k in range(len(texts)):
        seg = pcm[int(cuts[k] * SR):int(cuts[k + 1] * SR)]
        seg, off = _trim(seg)
        base = cuts[k] + off / SR
        clips.append(seg)
        words.append([(toks[k][i - first[k]], float(ts[i] - base), float(te[i] - base)) for i in range(first[k], last[k] + 1)])
    return clips, words, len(ok) / len(A)


def _norm_ar(s):
    """Arabic word for fuzzy comparison: no tashkeel / tatweel / punctuation, unified alef, ya and ta marbuta."""
    s = re.sub("[\u064B-\u0652\u0640]", "", s)
    s = re.sub("[^\u0621-\u064A]", "", s)
    return s.replace("أ", "ا").replace("إ", "ا").replace("آ", "ا").replace("ى", "ي").replace("ة", "ه")


def _sim(a, b):
    return difflib.SequenceMatcher(None, a, b).ratio() if a and b else 0.0


def whisper_words(pcm, work):
    """Real word timings of the generated narration from Groq Whisper: [(start, end, normalised word)] ([] if unavailable).
    Used to cut the narration into sentences exactly and to notice words the voice added by mistake."""
    if not os.getenv("GROQ_API_KEY"):
        return []
    try:
        f = work / "narration_check.wav"
        p = subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(SR), "-ac", "1", "-i", "-", "-ar", "16000",
                            "-ac", "1", "-f", "wav", "-"], input=pcm.astype(np.float32).tobytes(), capture_output=True, check=True)
        f.write_bytes(p.stdout)
        with open(f, "rb") as fh:
            r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions", timeout=240,
                              headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                              files={"file": ("narration.wav", fh, "audio/wav")},
                              data=[("model", "whisper-large-v3"), ("language", "ar"), ("response_format", "verbose_json"),
                                    ("timestamp_granularities[]", "word"), ("temperature", "0")])
        r.raise_for_status()
        return [(w["start"], w["end"], _norm_ar(w["word"])) for w in r.json().get("words", []) if _norm_ar(w["word"])]
    except Exception as e:  # noqa: BLE001
        log.warning("could not time the narration with Whisper (%s) - using pauses only", str(e)[:120])
        return []


def trim_extra_lead(pcm, words, first_text):
    """If the voice said something BEFORE the script (e.g. it read an instruction aloud), cut it off: find where the first
    words of the script start in the Whisper words. Returns (pcm, words)."""
    script = [_norm_ar(w) for w in first_text.split() if _norm_ar(w)][:3]
    if not script or len(words) < 3:
        return pcm, words
    best, best_score = 0, 0.0
    for o in range(0, min(len(words) - 2, 30)):
        score = sum(_sim(words[o + k][2], script[k]) for k in range(min(3, len(script)))) / min(3, len(script))
        if score > best_score + 0.05:
            best, best_score = o, score
        if score >= 0.8:
            break
    if best > 0 and best_score >= 0.6:
        cut = max(0.0, words[best][0] - 0.08)
        log.warning("removed %.1f s of unexpected speech before the script (%d words)", cut, best)
        return pcm[int(cut * SR):], [(s - cut, e - cut, w) for s, e, w in words[best:]]
    return pcm, words


def word_boundaries(texts, words):
    """Time of the pause between sentence k and k+1 from the Whisper words, or None when the counts do not fit."""
    counts = [len([w for w in t.split() if _norm_ar(w)]) for t in texts]
    if not words or sum(counts) == 0 or abs(len(words) - sum(counts)) > 0.35 * sum(counts) + 3:
        return None
    out, cum, last_j = [], 0, 0
    for k in range(len(texts) - 1):
        cum += counts[k]
        idx = min(len(words) - 1, max(1, round(cum / sum(counts) * len(words))))
        tail = _norm_ar(texts[k].split()[-1]) if texts[k].split() else ""
        cands = [j for j in range(max(last_j + 1, idx - 4), min(len(words), idx + 3)) if _sim(words[j - 1][2], tail) >= 0.7]
        j = min(cands, key=lambda c: abs(c - idx)) if cands else idx
        j = max(j, last_j + 1)
        out.append((words[j - 1][1] + words[min(j, len(words) - 1)][0]) / 2)
        last_j = j
    return out


def split_clip(pcm, texts, words=None):
    """Cut ONE long narration into one clip per text. The cut points start at the proportional position of each
    sentence and snap to the best nearby pause (sentence ends have longer pauses than commas)."""
    n = len(texts)
    if n == 1:
        return [trim_silence(pcm)]
    fr = int(0.02 * SR)
    m = len(pcm) // fr
    rms = np.sqrt((pcm[:m * fr].reshape(m, fr) ** 2).mean(axis=1))
    sil = rms < max(0.01, 0.06 * float(np.percentile(rms, 95)))
    runs, i = [], 0
    while i < m:
        if sil[i]:
            j = i
            while j < m and sil[j]:
                j += 1
            if j - i >= 8 and i > 0 and j < m:                 # an inner pause of at least 0.16 s
                runs.append(((i + j) / 2 * 0.02, (j - i) * 0.02))
            i = j
        else:
            i += 1
    voiced = np.flatnonzero(~sil)
    lead, tail = (voiced[0] * 0.02, (voiced[-1] + 1) * 0.02) if len(voiced) else (0.0, len(pcm) / SR)
    w = [len(t) + (6 if t[-1:] in ".!?؟…" else 2) for t in texts]
    wb = word_boundaries(texts, words) if words else None        # exact boundaries from Whisper when available
    cum, cuts, last = 0, [], lead
    for k in range(n - 1):
        cum += w[k]
        est = wb[k] if wb else lead + (tail - lead) * cum / sum(w)
        tol = 0.6 if wb else max(1.5, 0.12 * (tail - lead))
        near = [(d - 0.3 * abs(c - est), c) for c, d in runs if abs(c - est) <= tol and c > last + 0.3]
        cut = max(near)[1] if near else max(est, last + 0.3)
        cuts.append(cut)
        last = cut
    edges = [0.0] + cuts + [len(pcm) / SR]
    return [trim_silence(pcm[int(a * SR):int(b * SR)]) for a, b in zip(edges[:-1], edges[1:])]


def providers():
    if PROVIDER == "edge":
        return ["edge"]
    if PROVIDER in ("gemini", "groq"):
        return [PROVIDER, "edge"]
    return (["gemini"] if gemini_key() else []) + (["groq"] if os.getenv("GROQ_API_KEY") else []) + ["edge"]


def voice_key(provider):
    if provider == "gemini":
        return f"gemini:{GEMINI_VOICE}"
    return f"groq:{GROQ_MODEL}:{GROQ_VOICE}" if provider == "groq" else f"edge:{VOICE}:{TTS_RATE}"


def synth(text, tag, work, provider):
    """Text -> mono float32 PCM (silence trimmed) with the given engine."""
    if provider == "groq":
        parts = []
        for k, piece in enumerate(_split200(text)):
            f = work / f"tts_{tag}_{k}.wav"
            _groq_one(piece, f)
            parts.append(trim_silence(load_pcm(f)))
            parts.append(np.zeros(int(0.06 * SR), dtype=np.float32))
        return np.concatenate(parts[:-1])
    f = work / f"tts_{tag}.mp3"
    _edge(text, f)
    return trim_silence(load_pcm(f))


def synth_all(texts, cta, work, provider):
    """(clips, cta_clip, words) for the given engine. Gemini speaks everything in ONE request (the free quota is per
    request) and the result is cut with Whisper's word times (or, without a Groq key, at the pauses); the other engines
    speak sentence by sentence. `words` = per-clip [(word, t0, t1)] or None."""
    if provider == "gemini":
        allt = list(texts) + [cta]
        best = None                                           # (heard_share, pcm, parts, words)
        for take in range(2):
            pcm = _gemini_pcm("\n".join(allt), work)
            parts = words = None
            share = 0.0
            if os.getenv("GROQ_API_KEY"):
                try:
                    parts, words, share = align_clips(pcm, allt, work)
                except Exception as e:  # noqa: BLE001
                    log.warning("word alignment failed (%s)", str(e)[:150])
            else:
                share = 1.0                                   # cannot check without Whisper: accept the first take
            if best is None or share > best[0]:
                best = (share, pcm, parts, words)
            if share >= 0.88:
                break
            log.warning("DUBBING CHECK: only %.0f%% of the script was read as written (take %d) - %s", share * 100, take + 1,
                        "asking for a second take" if take == 0 else "keeping the better take")
        share, pcm, parts, words = best
        log.info("dubbing check: %.0f%% of the script words were heard as written", share * 100)
        if parts is None:
            parts, words = split_clip(pcm, allt), None
        return parts[:-1], parts[-1], (words[:-1] if words else None), (words[-1] if words else None)
    return ([synth(t, i, work, provider) for i, t in enumerate(texts)], synth(cta, "cta", work, provider), None, None)


def post_align(pcm, placed, cta_text, cta_start):
    """Word times for the captions measured on the FINAL narration (after speed change and placement), so the captions can
    never drift away from the voice. Used for every sentence that has no exact word times yet. Returns
    (words per sentence [(word, t0, t1)] or None, words of the CTA or None). Needs GROQ_API_KEY; any problem -> keeps what we have."""
    if not os.getenv("GROQ_API_KEY"):
        return None, None
    heard = whisper_word_dicts(pcm, Path(os.getenv("WORK_DIR", "/tmp")))
    toks = [t.split() for t, *_ in placed] + [cta_text.split()]
    flat = [w for ws in toks for w in ws]
    A = [_key(w) for w in flat]
    B = [_key(x["word"]) for x in heard]
    ts, te = [None] * len(A), [None] * len(A)
    for i, j, n in difflib.SequenceMatcher(None, A, B, autojunk=False).get_matching_blocks():
        for q in range(n):
            ts[i + q], te[i + q] = float(heard[j + q]["start"]), float(heard[j + q]["end"])
    ok = [i for i, v in enumerate(ts) if v is not None]
    if len(ok) < 0.6 * len(A):
        raise RuntimeError(f"only {len(ok)}/{len(A)} words matched the final narration")
    idx = np.arange(len(A))
    ts = np.interp(idx, ok, [ts[i] for i in ok])
    te = np.maximum(np.interp(idx, ok, [te[i] for i in ok]), ts + 0.05)
    out, pos = [], 0
    for ws in toks:
        out.append([(w, float(ts[pos + i]), float(te[pos + i])) for i, w in enumerate(ws)])
        pos += len(ws)
    return out[:-1], out[-1]



def calibrate(stored, work):
    """Characters per second the chosen voice speaks at natural speed. Remembered in `stored` (history.json), so the
    probe (one short request) is only needed the first time - the script is then written to the right length.
    Gemini gets no probe (its free quota is counted in requests): a default guess is used until the first video."""
    for prov in providers():
        key = voice_key(prov)
        if stored.get(key):
            return float(stored[key])
        if prov == "gemini":
            return GEMINI_CPS
        try:
            x = synth(PROBE, "probe", work, prov)
            stored[key] = round(len(PROBE) / (len(x) / SR), 2)
            log.info("voice calibration (%s): %.1f characters / second", key, stored[key])
            return stored[key]
        except Exception as e:  # noqa: BLE001
            log.warning("voice calibration with %s failed: %s", prov, str(e)[:200])
    return None


# ---------------------------------------------------------------- the narration
def build_voice(sentences, cta, duration, out_wav, work):
    """sentences: Arabic narration (list of short sentences), cta: the closing like/subscribe line,
    duration: length of the video in seconds.

    Returns {"timeline": [{text, start, end}], "cta": {text, start, end}, "body_end", "end_len", "speech_end",
    "video_stretch", "cps", "provider"}: the narration covers [START, video end]; the end card starts at body_end."""
    texts = [str(s).strip() for s in sentences if str(s).strip()]
    clips, cx, used, wds, cwd = None, None, None, None, None
    for prov in providers():
        try:
            clips, cx, wds, cwd = synth_all(texts, str(cta).strip(), work, prov)
            used = prov
            break
        except Exception as e:  # noqa: BLE001
            log.warning("voice engine %s failed (%s)%s", prov, str(e)[:250],
                        " - switching to the next engine for the WHOLE video" if prov != providers()[-1] else "")
    if not clips:
        raise RuntimeError("no Arabic speech was produced")
    raw = sum(len(x) for x in clips) / SR
    cps = sum(len(t) for t in texts) / raw                  # natural speed of this voice (for the next calibration)
    # last resort: when even the fastest voice + a 12 % slower video cannot hold the script, drop the longest middle
    # sentences - far better than freezing the picture while the voice keeps talking
    cap = duration * MAX_STRETCH - START - 0.15
    while len(clips) > 4 and sum(len(x) for x in clips) / SR / MAX_TEMPO + MIN_GAP * (len(clips) - 1) > cap:
        k = max(range(1, len(clips) - 1), key=lambda i: len(clips[i]))
        log.warning("script too long for this video - dropping sentence: %s", texts[k][:60])
        del clips[k], texts[k]
        if wds:
            del wds[k]
    n = len(clips)
    raw = sum(len(x) for x in clips) / SR

    # one common tempo so the narration fills the whole video (speed up when long, relax a little when short)
    window = max(3.0, duration - START - 0.15)
    tempo = min(MAX_TEMPO, max(MIN_TEMPO, (raw + MIN_GAP * (n - 1)) / window))
    clips = [change_tempo(x, tempo) for x in clips]
    total = sum(len(x) for x in clips) / SR
    stretch = 1.0
    if total + MIN_GAP * (n - 1) > window + 0.05:           # still too long: slow the VIDEO a little instead of freezing it
        stretch = min(MAX_STRETCH, (total + MIN_GAP * (n - 1) + START + 0.25) / duration)
        window = duration * stretch - START - 0.15
    vlen = duration * stretch
    gap = min(MAX_GAP, max(MIN_GAP, (window - total) / (n - 1))) if n > 1 else 0.0

    placed, t = [], START
    for k, (text, x) in enumerate(zip(texts, clips)):
        w_abs = [(w, t + a / tempo, t + b / tempo) for w, a, b in wds[k]] if wds else None     # true word times -> captions
        placed.append((text, t, t + len(x) / SR, x, w_abs))
        t += len(x) / SR + gap
    speech_end = placed[-1][2]
    body_end = max(vlen, speech_end + 0.3)                  # the end card starts when both video and narration are done

    cta_start = body_end + 0.3
    cta_end = cta_start + len(cx) / SR
    end_len = max(END_MIN, cta_end + 1.2 - body_end)

    buf = np.zeros(int((cta_end + 2.0) * SR), dtype=np.float32)
    for _, s, _, x, _ in placed:
        a = int(s * SR)
        buf[a:a + len(x)] += x
    a = int(cta_start * SR)
    buf[a:a + len(cx)] += cx
    buf *= 0.7 / (float(np.abs(buf).max()) or 1.0)
    pcm = (np.clip(buf[:int((cta_end + 0.6) * SR)], -1, 1) * 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())

    log.info("voice (%s): %d sentences cover %.1f-%.1f s of a %.1f s video (tempo %.2fx, video slowed x%.2f, pause "
             "%.2f s); CTA %.1f-%.1f s; end card %.1f s", used, n, START, speech_end, duration, tempo, stretch, gap,
             cta_start, cta_end, end_len)
    if speech_end > vlen + 0.2:
        log.warning("narration is %.1f s longer than the video - the last frame is held for that time", speech_end - vlen)
    if speech_end < vlen - 4:
        log.warning("narration ends %.1f s before the video ends (script too short for this voice)", vlen - speech_end)
    cta_words = [(w, cta_start + a, cta_start + b) for w, a, b in cwd] if cwd else None
    if any(p[4] is None for p in placed) or cta_words is None:
        try:                                              # no exact word times yet: measure them on the final narration
            fixed, cfix = post_align(buf[:int((cta_end + 0.6) * SR)], placed, str(cta).strip(), cta_start)
            if fixed:
                placed = [(t_, s, e, x, w_ if w_ is not None else fixed[k]) for k, (t_, s, e, x, w_) in enumerate(placed)]
                cta_words = cta_words or cfix
                log.info("captions: real word times measured on the final narration")
        except Exception as e:  # noqa: BLE001
            log.warning("could not measure word times (%s) - captions use proportional timing", str(e)[:150])
    return {"timeline": [{"text": t_, "start": s, "end": e, "words": w_} for t_, s, e, _, w_ in placed],
            "cta": {"text": str(cta).strip(), "start": cta_start, "end": cta_end, "words": cta_words},
            "body_end": body_end, "end_len": end_len, "speech_end": speech_end, "video_stretch": stretch,
            "cps": cps, "provider": used}
