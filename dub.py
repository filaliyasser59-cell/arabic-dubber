"""Step 4: Arabic MSA voice-over using Groq TTS (primary), VoiceRSS (fallback), strict non-overlap."""
import os
import wave
import requests
import numpy as np
from utils import log, retry, run

SR = 48000
# الصوت الافتراضي هو "noura" (فصحى سعودية) في Groq، ويمكنك تغييره إلى "fahad"
GROQ_VOICE = os.getenv("GROQ_TTS_VOICE", "noura") 
MAX_TEMPO = 1.35

def synth_segment(text, out):
    """توليد الصوت عبر Groq أولاً، ثم VoiceRSS كاحتياطي."""
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    voicerss_key = os.getenv("VOICERSS_API_KEY", "").strip()

    # 1. المحاولة عبر Groq Orpheus
    if groq_key:
        try:
            url = "https://api.groq.com/openai/v1/audio/speech"
            headers = {"Authorization": f"Bearer {groq_key}", "Content-Type": "application/json"}
            payload = {"model": "canopylabs/orpheus-arabic-saudi", "input": text, "voice": GROQ_VOICE}
            r = requests.post(url, headers=headers, json=payload, timeout=60)
            r.raise_for_status()
            out.write_bytes(r.content)
            if out.stat().st_size > 500:
                return
        except Exception as e:
            log.warning("Groq TTS failed (%s) - trying VoiceRSS", str(e)[:120])

    # 2. المحاولة عبر VoiceRSS
    if voicerss_key:
        try:
            url = f"https://api.voicerss.org/?key={voicerss_key}&hl=ar-sa&c=WAV&f=48khz_16bit_mono&src={requests.utils.quote(text)}"
            r = requests.get(url, timeout=60)
            r.raise_for_status()
            out.write_bytes(r.content)
            if out.stat().st_size > 500:
                return
        except Exception as e:
            log.warning("VoiceRSS failed (%s) - falling back to gTTS", str(e)[:120])

    # 3. الخيار الأخير: gTTS (قد يكون روبوتياً، لكنه يضمن وجود صوت)
    from gtts import gTTS
    gTTS(text=text, lang="ar").save(str(out))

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
    valid_lines = [t for t in lines if t and t.strip()]
    if not valid_lines: raise RuntimeError("no Arabic text to synthesize")

    clips = []
    for i, text in enumerate(lines):
        if text and text.strip():
            mp3 = work / f"tts_{i}.mp3"
            try:
                synth_segment(text.strip(), mp3)
                clips.append((i, mp3, trim_silence(load_pcm(mp3))))
            except Exception as e:
                log.warning("TTS failed for line %d: %s", i, str(e)[:100])

    if not clips: raise RuntimeError("no speech produced")

    total_dur = max(s["end"] for s in segs) + 90
    buf = np.zeros(int(total_dur * SR), dtype=np.float32)
    timeline, tempos = [], []
    last_end = 0.0  # منع التداخل

    for k, (i, mp3, x) in enumerate(clips):
        s, e = segs[i]["start"], segs[i]["end"]
        nxt = segs[clips[k + 1][0]]["start"] if k + 1 < len(clips) else e + 1.0
        allowed = max(e - s, min(nxt - s - 0.08, (e - s) * 1.2), 0.6)
        tempo = min(MAX_TEMPO, len(x) / SR / allowed) if len(x) / SR > allowed else 1.0
        
        if tempo > 1.01:
            x = trim_silence(load_pcm(mp3, tempo))
        
        start = max(s, last_end + 0.08)
        a = int(start * SR)
        n = min(len(x), len(buf) - a)
        if n > 0:
            buf[a:a + n] += x[:n]
            timeline.append({"text": lines[i].strip(), "start": start, "end": start + n / SR})
            last_end = start + n / SR
        tempos.append(tempo)

    buf *= 0.7 / (float(np.abs(buf).max()) or 1.0)
    pcm = (np.clip(buf[:int(last_end * SR) + SR // 2], -1, 1) * 32767).astype(np.int16)
    
    with wave.open(str(out_wav), "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(SR); w.writeframes(pcm.tobytes())
        
    log.info("MSA voice track %.1f s, %d clips", last_end, len(clips))
    return timeline, last_end
