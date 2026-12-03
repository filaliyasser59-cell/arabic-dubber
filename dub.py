"""Step 4: Arabic voice-over.

The whole script is spoken as ONE continuous narration that starts at the first second of the video and is stretched
(or relaxed) so that it ends exactly at the last second - no silent half-video. After the video ends, a separate
"like + subscribe" line is spoken over the end card."""
import asyncio
import os
import wave

import numpy as np

from utils import log, retry, run

SR = 48000
VOICE = os.getenv("TTS_VOICE", "ar-SA-HamedNeural")      # ar-EG-ShakirNeural, ar-AE-HamdanNeural, ar-SA-ZariyahNeural...
TTS_RATE = os.getenv("TTS_RATE", "+8%")                  # base speed of the voice (edge-tts syntax, e.g. +10%)
MAX_TEMPO = float(os.getenv("MAX_TEMPO", "1.40"))        # never speed the voice up more than this (still natural)
MIN_TEMPO = float(os.getenv("MIN_TEMPO", "0.94"))        # never slow it down more than this
START = 0.35                                             # first word starts here (s)
MIN_GAP, MAX_GAP = 0.12, 0.80                            # pause between two sentences (s)
END_MIN = 4.8                                            # shortest end card (s)


def synth_segment(text, out, rate=None):
    """Free Microsoft neural voices through edge-tts; falls back to Google TTS. Writes an mp3 file."""
    rate = rate or TTS_RATE

    def _edge(_attempt):
        import edge_tts
        asyncio.run(edge_tts.Communicate(text, VOICE, rate=rate).save(str(out)))
        if not out.exists() or out.stat().st_size < 500:
            raise RuntimeError("empty edge-tts audio")

    try:
        retry(_edge, attempts=3, delays=(2, 5, 10), what="edge-tts")
    except Exception as e:  # noqa: BLE001
        log.warning("edge-tts failed (%s) - falling back to gTTS", str(e)[:120])
        from gtts import gTTS
        gTTS(text=text, lang="ar").save(str(out))


def load_pcm(path, tempo=1.0):
    """Decode to mono float32 at 48 kHz, optionally changing the speed (pitch preserved)."""
    af = (f"atempo={tempo:.4f}," if abs(tempo - 1.0) > 0.01 else "") + "aresample=48000"
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-af", af, "-ac", "1", "-f", "s16le", "-"]).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def trim_silence(x, thr=0.01, keep=0.04):
    idx = np.flatnonzero(np.abs(x) > thr)
    if len(idx) == 0:
        return x
    k = int(keep * SR)
    return x[max(0, idx[0] - k):idx[-1] + k]


def build_voice(sentences, cta, duration, out_wav, work):
    """sentences: Arabic narration (list of short sentences), cta: the closing like/subscribe line,
    duration: length of the video in seconds.

    Returns {"timeline": [{text, start, end}], "cta": {text, start, end}, "body_end", "end_len", "speech_end"}:
    the narration covers [START, duration]; the end card starts at body_end and lasts end_len seconds."""
    clips = []
    for i, text in enumerate(sentences):
        text = str(text).strip()
        if text:
            mp3 = work / f"tts_{i}.mp3"
            synth_segment(text, mp3)
            clips.append((text, mp3, trim_silence(load_pcm(mp3))))
    if not clips:
        raise RuntimeError("no Arabic speech was produced")
    n = len(clips)
    window = max(3.0, duration - START - 0.15)

    # one common tempo so the narration fills the whole video (speed up when long, relax a little when short)
    raw = sum(len(x) for _, _, x in clips) / SR
    tempo = min(MAX_TEMPO, max(MIN_TEMPO, (raw + MIN_GAP * (n - 1)) / window))
    if abs(tempo - 1.0) > 0.01:
        clips = [(t, mp3, trim_silence(load_pcm(mp3, tempo))) for t, mp3, _ in clips]
    total = sum(len(x) for _, _, x in clips) / SR
    gap = min(MAX_GAP, max(MIN_GAP, (window - total) / (n - 1))) if n > 1 else 0.0

    placed, t = [], START
    for text, _, x in clips:
        placed.append((text, t, t + len(x) / SR, x))
        t += len(x) / SR + gap
    speech_end = placed[-1][2]
    body_end = max(duration, speech_end + 0.3)         # the end card starts when both video and narration are done

    cta_text = str(cta).strip()
    cta_mp3 = work / "tts_cta.mp3"
    synth_segment(cta_text, cta_mp3)
    cx = trim_silence(load_pcm(cta_mp3))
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

    log.info("voice: %d sentences cover %.1f-%.1f s of a %.1f s video (tempo %.2fx, pause %.2f s); CTA %.1f-%.1f s; "
             "end card %.1f s", n, START, speech_end, duration, tempo, gap, cta_start, cta_end, end_len)
    if speech_end < duration - 4:
        log.warning("narration ends %.1f s before the video ends - raise ARABIC_CPS or TTS_RATE is too fast", duration - speech_end)
    return {"timeline": [{"text": t_, "start": s, "end": e} for t_, s, e, _ in placed],
            "cta": {"text": cta_text, "start": cta_start, "end": cta_end},
            "body_end": body_end, "end_len": end_len, "speech_end": speech_end}
