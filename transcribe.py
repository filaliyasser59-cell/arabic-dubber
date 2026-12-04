"""Step 2: Hindi speech -> timed segments (faster-whisper on CPU, or Groq Whisper API if GROQ_API_KEY is set)."""
import os
import re
from pathlib import Path

import requests

from utils import log, run

MODEL = os.getenv("WHISPER_MODEL", "small")     # "medium" is more accurate for Hindi but slower
SRC_LANG = os.getenv("SRC_LANG", "hi")


def extract_audio(video, out):
    run(["ffmpeg", "-y", "-v", "error", "-i", video, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "libmp3lame",
         "-b:a", "48k", out])
    return out


def _groq(audio, hint=""):
    data = {"model": "whisper-large-v3", "language": SRC_LANG, "response_format": "verbose_json", "temperature": 0}
    if hint:
        data["prompt"] = hint[:200]                 # the video title helps Whisper with names and technical words
    with open(audio, "rb") as f:
        r = requests.post("https://api.groq.com/openai/v1/audio/transcriptions", timeout=180,
                          headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                          files={"file": (Path(audio).name, f, "audio/mpeg")}, data=data)
    r.raise_for_status()
    return [{"start": s["start"], "end": s["end"], "text": s["text"].strip()} for s in r.json()["segments"]]


def english(audio):
    """Whisper's own English translation of the speech: a second opinion on what the speaker meant. The script writer
    compares it with the Hindi text, which removes most mistakes of the speech recognition. '' when unavailable."""
    if not os.getenv("GROQ_API_KEY"):
        return ""
    try:
        with open(audio, "rb") as f:
            r = requests.post("https://api.groq.com/openai/v1/audio/translations", timeout=180,
                              headers={"Authorization": "Bearer " + os.environ["GROQ_API_KEY"]},
                              files={"file": (Path(audio).name, f, "audio/mpeg")},
                              data={"model": "whisper-large-v3", "response_format": "json", "temperature": 0})
        r.raise_for_status()
        return (r.json().get("text") or "").strip()
    except Exception as e:  # noqa: BLE001
        log.warning("English cross-check unavailable (%s)", str(e)[:120])
        return ""


def _local(audio):
    """faster-whisper on CPU. The audio is decoded by FFmpeg and passed as an array (no PyAV decoding needed)."""
    import numpy as np
    from faster_whisper import WhisperModel
    raw = run(["ffmpeg", "-v", "error", "-i", str(audio), "-ac", "1", "-ar", "16000", "-f", "s16le", "-"]).stdout
    wave = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel(MODEL, device="cpu", compute_type="int8")
    segs, _ = model.transcribe(wave, language=SRC_LANG, vad_filter=True, beam_size=5,
                               condition_on_previous_text=False)
    return [{"start": s.start, "end": s.end, "text": s.text.strip()} for s in segs]


def tidy(segs):
    """Drop empty/very short pieces and immediate repeats (a typical Whisper hallucination)."""
    out = []
    for s in segs:
        if len(s["text"]) < 2 or s["end"] - s["start"] < 0.3 or (out and out[-1]["text"] == s["text"]):
            continue
        out.append(s)
    return out


def split_long(segs, max_len=8.0):
    """Cut segments longer than 8 s at sentence ends (time shared by text length) so the dub stays in sync."""
    out = []
    for s in segs:
        parts = [p.strip() for p in re.split(r"(?<=[\u0964.?!])\s+", s["text"]) if p.strip()]
        if s["end"] - s["start"] <= max_len or len(parts) < 2:
            out.append(s)
            continue
        total, t = sum(len(p) for p in parts), s["start"]
        for p in parts:
            d = (s["end"] - s["start"]) * len(p) / total
            out.append({"start": t, "end": t + d, "text": p})
            t += d
    return out


def merge_beats(segs, min_len=2.6, max_len=7.0, max_gap=0.7):
    """Join tiny neighbouring pieces into beats of about 3-7 s: the script is then written as flowing sentences
    instead of fragments, and each Arabic line has enough time to sound natural."""
    out = []
    for s in segs:
        if out and (out[-1]["end"] - out[-1]["start"] < min_len) and s["start"] - out[-1]["end"] <= max_gap \
                and s["end"] - out[-1]["start"] <= max_len:
            out[-1] = {"start": out[-1]["start"], "end": s["end"], "text": out[-1]["text"] + " " + s["text"]}
        else:
            out.append(dict(s))
    if len(out) > 1 and out[-1]["end"] - out[-1]["start"] < 1.2 and out[-1]["start"] - out[-2]["end"] <= max_gap:
        out[-2] = {"start": out[-2]["start"], "end": out[-1]["end"], "text": out[-2]["text"] + " " + out[-1]["text"]}
        out.pop()
    return out


def transcribe(video, work, title=""):
    """-> (timed beats in the original language, English translation of the whole speech or '')."""
    audio = extract_audio(video, work / "audio.mp3")
    try:
        segs = _groq(audio, title) if os.getenv("GROQ_API_KEY") else _local(audio)
    except Exception as e:  # noqa: BLE001
        if not os.getenv("GROQ_API_KEY"):
            raise
        log.warning("Groq failed (%s) - using local faster-whisper", str(e)[:120])
        segs = _local(audio)
    segs = merge_beats(split_long(tidy(segs)))
    if not segs or sum(s["end"] - s["start"] for s in segs) < 3:
        raise RuntimeError("no speech detected in the video")
    log.info("%d speech beats, %.0f s of speech", len(segs), sum(s["end"] - s["start"] for s in segs))
    return segs, english(audio)
