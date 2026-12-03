"""Step 4: Arabic voice-over: Groq TTS (optional), edge-tts, gTTS fallback."""
import asyncio
import os
import wave
import requests

import numpy as np

from utils import log, retry, run

SR = 48000
VOICE = os.getenv("TTS_VOICE", "ar-SA-HamedNeural")
MAX_TEMPO = float(os.getenv("MAX_TEMPO", "1.35"))

def synth_segment(text, out):
    """Generate speech. Try Groq (if key), then edge-tts, then gTTS."""
    # 1. Groq Orpheus (الأكثر استقراراً على GitHub Actions)
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    if groq_key:
        try:
            url = "https://api.groq.com/openai/v1/audio/speech"
            headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
            payload = {"model": "canopylabs/orpheus-arabic-saudi", "input": text, "voice": "fahad"}
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            out.write_bytes(r.content)
            if out.stat().st_size > 500:
                return
        except Exception as e:
            log.warning("Groq TTS failed (%s) - trying edge-tts", str(e)[:120])

    # 2. Edge-TTS (مع مهلة زمنية)
    def _edge(_attempt):
        import edge_tts
        rate = os.getenv("TTS_RATE", "+15%")
        async def _run():
            communicate = edge_tts.Communicate(text, VOICE, rate=rate)
            await asyncio.wait_for(communicate.save(str(out)), timeout=60)
        asyncio.run(_run())
        if not out.exists() or out.stat().st_size < 500:
            raise RuntimeError("empty edge-tts audio")

    try:
        retry(_edge, attempts=2, delays=(2, 5), what="edge-tts")
        return
    except Exception as e:
        log.warning("edge-tts failed (%s) - falling back to gTTS", str(e)[:120])

    # 3. gTTS (الخيار الأخير)
    try:
        from gtts import gTTS
        gTTS(text=text, lang="ar").save(str(out))
        if not out.exists() or out.stat().st_size < 500:
            raise RuntimeError("empty gTTS audio")
    except Exception as e:
        raise RuntimeError(f"all TTS engines failed: {str(e)[:200]}")

def load_pcm(path, tempo=1.0):
    af = (f"atempo={tempo:.4f}," if tempo > 1.01 else "") + "aresample=48000"
    raw = run(["ffmpeg", "-v", "error", "-i", path, "-af", af, "-ac", "1", "-f", "s16le", "-"]).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0

def trim_silence(x, thr=0.01, keep=0.04):
    idx = np.flatnonzero(np.abs(x) > thr)
    if len(idx) == 0: return x
    k = int(keep * SR)
    return x[max(0, idx[0] - k):idx[-1] + k]

def build_voice(segs, lines, out_wav, work):
    # التحقق من وجود نصوص عربية صالحة
    valid_lines = [t for t in lines if t and t.strip()]
    if not valid_lines:
        raise RuntimeError("no Arabic text to synthesize: the 'lines' list is empty or contains only whitespace")

    clips = []
    for i, text in enumerate(lines):
        if text and text.strip():
            mp3 = work / f"tts_{i}.mp3"
            try:
                synth_segment(text.strip(), mp3)
                clips.append((i, mp3, trim_silence(load_pcm(mp3))))
            except Exception as e:
                log.warning("TTS failed for line %d: %s", i, str(e)[:100])

    if not clips:
        raise RuntimeError("no Arabic speech was produced: all TTS attempts failed for every line")

    buf = np.zeros(int((max(s["end"] for s in segs) + 90) * SR), dtype=np.float32)
    timeline, tempos = [], []

    for k, (i, mp3, x) in enumerate(clips):
        s, e = segs[i]["start"], segs[i]["end"]
        nxt = segs[clips[k + 1][0]]["start"] if k + 1 < len(clips) else e + 1.0
        allowed = max(e - s, min(nxt - s - 0.08, (e - s) * 1.2), 0.6)
        tempo = min(MAX_TEMPO, len(x) / SR / allowed) if len(x) / SR > allowed else 1.0

        if tempo > 1.01:
            x = trim_silence(load_pcm(mp3, tempo))

        start = s
        a = int(start * SR)
        n = min(len(x), len(buf) - a)
        buf[a:a + n] += x[:n]

        timeline.append({"text": lines[i].strip(), "start": start, "end": start + n / SR})
        tempos.append(tempo)

    buf *= 0.7 / (float(np.abs(buf).max()) or 1.0)
    pcm = (np.clip(buf[:int(max(x["end"] for x in timeline) * SR) + SR // 2], -1, 1) * 32767).astype(np.int16)

    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())

    log.info("voice track %.1f s, %d clips, max speed-up %.2fx", max(x["end"] for x in timeline), len(clips), max(tempos))
    return timeline, max(x["end"] for x in timeline)
