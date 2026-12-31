"""Modesty filter: skip source videos that show immodest clothing or suggestive content.

A few frames of the downloaded video are shown to a vision model (Gemini, or Groq's vision model as a second chance).
The rule is deliberately narrow: ordinary girls / women in everyday clothes are fine; only clearly revealing clothing
(bikini, swimwear, underwear, very short shorts / skirts, see-through / bare-body outfits), suggestive posing or nudity
rejects a video.

The filter can never stop the project: if the check itself fails (no key, quota, network) the verdict is "unknown" and the
video is used (set MODESTY_STRICT=1 to reject unknown videos instead; MODESTY_FILTER=0 switches the filter off)."""
import base64
import json
import os
import re

import requests

from utils import log, probe, run

PROMPT = """You review frames of ONE short video for a family-friendly Arabic channel with a conservative audience.
Flag the video ONLY if you clearly see at least one of these:
 (a) a woman or girl in a bikini, swimsuit, underwear or lingerie; very short shorts or a very short skirt; a low-cut,
     tight, see-through or crop outfit that exposes the midriff, back, chest, shoulders or thighs in a revealing way;
 (b) sexually suggestive posing, dancing or behaviour, or the camera lingering on body parts;
 (c) nudity or exposed intimate areas of anyone;
 (d) kissing, sexual acts or romantic intimacy.
Ordinary everyday clothing on girls and women (jeans, long trousers, dresses or skirts to the knee or longer, jackets, coats,
t-shirts, sportswear that is not revealing, with or without a headscarf) is FINE and must NOT be flagged. Being a woman or a
girl is never a reason by itself. Men in normal clothes or sportswear are fine unless nude or sexual. When in doubt, do not flag.
ALSO describe what the frames show, precisely (it is used to check the narration): the exact species / type of every animal and
object (say "lion" or "tiger", "electric tricycle" or "car" - only if you can tell), the place, any readable on-screen text, and what happens.
Answer ONLY with JSON: {"flag": true or false, "reason": "short English reason", "confidence": number between 0 and 1,
"scene": {"subjects": ["exact species / object types"], "setting": "...", "on_screen_text": ["..."], "action": "one sentence"}}"""

HARM = ["HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH", "HARM_CATEGORY_DANGEROUS_CONTENT"]
GEMINI_MODELS = [m.strip() for m in os.getenv(
    "VISION_MODELS", "gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite,gemini-2.5-flash").split(",") if m.strip()]
GROQ_VISION = os.getenv("GROQ_VISION_MODEL", "meta-llama/llama-4-scout-17b-16e-instruct")


class Rejected(Exception):
    """The source video was rejected by the modesty filter."""


def _frames(video, work, n):
    """n small JPEGs (bytes) spread over the video."""
    dur = max(1.0, probe(video)["duration"])
    out = []
    for i in range(n):
        f = work / f"safety_{i}.jpg"
        try:
            run(["ffmpeg", "-y", "-v", "error", "-nostdin", "-ss", f"{dur * (i + 0.5) / n:.2f}", "-i", str(video), "-frames:v", "1",
                 "-vf", "scale=512:-2", "-q:v", "5", str(f)])
            out.append(f.read_bytes())
        except Exception:  # noqa: BLE001
            continue
    return out


def _parse(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON in the answer")
    d = json.loads(m.group(0))
    scene = d.get("scene") if isinstance(d.get("scene"), dict) else None
    return bool(d.get("flag")), str(d.get("reason") or ""), float(d.get("confidence") or 0.0), scene


def _gemini(frames, key):
    last = "no model"
    for model in GEMINI_MODELS:
        body = {"contents": [{"role": "user", "parts": [{"text": PROMPT}] + [
            {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(b).decode()}} for b in frames]}],
                "generationConfig": {"temperature": 0, "responseMimeType": "application/json"},
                "safetySettings": [{"category": c, "threshold": "BLOCK_NONE"} for c in HARM]}
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": key}, json=body, timeout=120)
            if r.status_code != 200:
                last = f"{model}: HTTP {r.status_code}"
                continue
            j = r.json()
            if (j.get("promptFeedback") or {}).get("blockReason"):          # the model refused to look: that itself is a sign
                return True, "blocked by the model's safety filter (" + j["promptFeedback"]["blockReason"] + ")", 1.0, None
            cand = (j.get("candidates") or [{}])[0]
            if cand.get("finishReason") in ("SAFETY", "PROHIBITED_CONTENT", "IMAGE_SAFETY"):
                return True, "blocked by the model's safety filter", 1.0, None
            return _parse("".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", [])))
        except Exception as e:  # noqa: BLE001
            last = f"{model}: {str(e)[:100]}"
    raise RuntimeError(last)


def _groq(frames, key):
    body = {"model": GROQ_VISION, "temperature": 0, "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": [{"type": "text", "text": PROMPT}] + [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(b).decode()}}
                for b in frames[:5]]}]}
    r = requests.post("https://api.groq.com/openai/v1/chat/completions", headers={"Authorization": "Bearer " + key},
                      json=body, timeout=120)
    r.raise_for_status()
    return _parse(r.json()["choices"][0]["message"]["content"])


def check(video, work):
    """-> (verdict, reason, scene): verdict True = fine, False = reject, None = could not check; scene = what the frames show
    (dict with subjects / setting / on_screen_text / action) or None. One vision call does both jobs."""
    if os.getenv("MODESTY_FILTER", "1") == "0":
        return True, "filter off", None
    from dub import gemini_key
    frames = _frames(video, work, 8)
    if len(frames) < 3:
        return None, "could not read frames", None
    attempts = []
    if gemini_key():
        attempts.append(("gemini", lambda: _gemini(frames, gemini_key())))
    if os.getenv("GROQ_API_KEY"):
        attempts.append(("groq", lambda: _groq(frames, os.environ["GROQ_API_KEY"])))
    for name, fn in attempts:
        try:
            flag, reason, conf, scene = fn()
        except Exception as e:  # noqa: BLE001
            log.warning("modesty check with %s failed: %s", name, str(e)[:160])
            continue
        log.info("modesty check (%s): flag=%s confidence=%.2f %s", name, flag, conf, reason[:120])
        if scene:
            log.info("scene: %s", str(scene)[:300])
        return (not (flag and conf >= 0.5)), reason, scene
    return None, "no vision model available", None
