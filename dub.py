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
import os
import subprocess
import time
import wave

import numpy as np
import requests

from utils import log, retry, run

SR = 48000
PROVIDER = os.getenv("TTS_PROVIDER", "auto").lower()
GEMINI_VOICE = os.getenv("GEMINI_TTS_VOICE", "Puck")     # Puck (upbeat), Fenrir (excitable), Charon, Orus, Kore, Zephyr...
GEMINI_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_TTS_MODELS", "gemini-3.8-flash-tts,gemini-3.8-flash-lite-tts,gemini-3.1-flash-tts-preview,"
    "gemini-2.5-flash-preview-tts").split(",") if m.strip()]    # each model has its own free daily quota: they are tried in order
GEMINI_STYLE = os.getenv("GEMINI_TTS_STYLE", "Say this in an energetic, warm, enthusiastic Arabic storyteller voice, clearly "
                         "and at a lively pace, pronouncing every word exactly as written: ")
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
END_MIN = 4.8                                            # shortest end card (s)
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
            body = {"contents": [{"role": "user", "parts": [{"text": (GEMINI_STYLE if styled else "") + text}]}],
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


def split_clip(pcm, texts):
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
    cum, cuts, last = 0, [], lead
    for k in range(n - 1):
        cum += w[k]
        est = lead + (tail - lead) * cum / sum(w)
        near = [(d - 0.3 * abs(c - est), c) for c, d in runs if abs(c - est) <= max(1.5, 0.12 * (tail - lead)) and c > last + 0.3]
        cut = max(near)[1] if near else est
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
    """(clips, cta_clip) for the given engine. Gemini speaks everything in ONE request (the free quota is per request)
    and the result is cut at the pauses; the other engines speak sentence by sentence."""
    if provider == "gemini":
        pcm = _gemini_pcm("\n".join(list(texts) + [cta]), work)
        parts = split_clip(pcm, list(texts) + [cta])
        return parts[:-1], parts[-1]
    return [synth(t, i, work, provider) for i, t in enumerate(texts)], synth(cta, "cta", work, provider)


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
    clips, cx, used = None, None, None
    for prov in providers():
        try:
            clips, cx = synth_all(texts, str(cta).strip(), work, prov)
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
    for text, x in zip(texts, clips):
        placed.append((text, t, t + len(x) / SR, x))
        t += len(x) / SR + gap
    speech_end = placed[-1][2]
    body_end = max(vlen, speech_end + 0.3)                  # the end card starts when both video and narration are done

    cta_start = body_end + 0.45
    cta_end = cta_start + len(cx) / SR
    end_len = max(END_MIN, cta_end + 1.3 - body_end)

    buf = np.zeros(int((cta_end + 2.0) * SR), dtype=np.float32)
    for _, s, _, x in placed:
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
    return {"timeline": [{"text": t_, "start": s, "end": e} for t_, s, e, _ in placed],
            "cta": {"text": str(cta).strip(), "start": cta_start, "end": cta_end},
            "body_end": body_end, "end_len": end_len, "speech_end": speech_end, "video_stretch": stretch,
            "cps": cps, "provider": used}
