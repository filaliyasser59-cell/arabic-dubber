"""Step 3: understand the foreign video, then WRITE a fresh Arabic narration for it (not a translation)."""
import json
import os
import random
import re
import time

import requests

from utils import log, retry

CPS = float(os.getenv("ARABIC_CPS", "13"))      
SRC_LANG = os.getenv("SRC_LANG", "hi")
LANG_NAME = {"hi": "Hindi", "en": "English", "ur": "Urdu", "es": "Spanish", "fr": "French"}.get(SRC_LANG, SRC_LANG)
AR = re.compile(r"[\u0600-\u06FF]")
FOREIGN = re.compile(r"[A-Za-z\u0900-\u097F]")  
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]
OUTROS = [
    "إذا أعجبك الفيديو، لا تنسَ الاشتراك وتفعيل الجرس!",
    "اضغط لايك واشترك ليصلك كل جديد ومثير!",
    "هل أعجبك؟ شارك الفيديو واشترك في القناة!",
    "لا تنسَ اللايك والاشتراك لدعمنا لنقدم المزيد!"
]

SYSTEM = ("You are a senior Arabic scriptwriter for viral short videos (TikTok, Reels, Shorts). "
          "You answer with one valid JSON object and nothing else.")

UNDERSTAND_PROMPT = """Prepare the facts of a short video for a scriptwriter.
Below are the title and the speech-to-text transcript ({lang}) of a short "facts" video, cut into timed segments.
Return ONLY JSON:
{{"topic": "what the video is about, one English sentence",
 "facts": ["every distinct fact or claim in clear English, in the order told; numbers and names exact"],
 "names": {{"name or term as in the video (Latin letters)": "its usual Arabic spelling, or the Arabic word when one exists"}},
 "unsure": ["parts of the transcript that look wrong or unclear"]}}
TITLE: {title}
SEGMENTS:
"""

WRITE_PROMPT = """Write the Arabic voice-over for a short vertical video.
This is NOT a translation. Re-tell the information in your own words, the way a gifted Arabic storyteller would.

VIDEO BRIEF
topic: {topic}
facts: {facts}
Arabic spelling of names: {names}

BEATS: The video is cut into timed beats (total duration is {total_sec} seconds). Write exactly ONE Arabic line per beat.
**CRITICAL: YOU MUST FILL THE ENTIRE VIDEO. DO NOT LEAVE THE END SILENT. Expand on the facts if necessary to cover the full duration.**

STYLE
- Simple, clear, spoken Arabic that every Arab viewer understands. Never literal.
- The lines together are ONE story with rhythm: a gripping opening line, short punchy sentences, a surprising payoff.
- Keep every fact, number and name. 
- Every line MUST stay within its max_chars.
- Arabic script only: no English or {lang} letters. Write numbers below eleven as words.
- Never mention the original video, the channel, or "the video".
- "hook": a curiosity-sparking Arabic opening line, max 6 words.
- "title": Arabic, max 60 characters, no emoji. "description": two short Arabic sentences.
- "hashtags": 5 short words without '#'.
- {bonus_rule}
Return ONLY JSON: {{"lines": ["..."], "hook": "...", "title": "...", "description": "...", "hashtags": ["..."], "bonus": "..."}}
BEATS:
"""

def _models():
    forced = [m.strip() for m in os.getenv("LLM_MODEL", "").split(",") if m.strip()]
    if forced: return forced
    if os.getenv("ANTHROPIC_API_KEY"): return ["claude-sonnet-5-5"]
    base = os.getenv("LLM_BASE_URL", "")
    if "groq" in base: return ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    if "googleapis" in base: return ["gemini-2.5-flash"]
    return ["llama-3.3-70b-versatile"]

def _post(url, headers, payload):
    for i in range(4):
        r = requests.post(url, headers=headers, json=payload, timeout=150)
        if r.status_code in (429, 500, 502, 503, 504) and i < 3:
            wait = min(60, 6 * 2 ** i)
            time.sleep(wait + random.uniform(0, 2))
            continue
        return r
    return r

def _call(model, prompt, temperature):
    if os.getenv("ANTHROPIC_API_KEY"):
        r = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                  {"model": model, "max_tokens": 4000, "temperature": temperature, "system": SYSTEM,
                   "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = r.json()["content"][0]["text"]
    elif os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"):
        url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + os.environ["LLM_API_KEY"]}
        body = {"model": model, "temperature": temperature, "max_tokens": 4000,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        r = _post(url, headers, {**body, "response_format": {"type": "json_object"}})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    else:
        raise RuntimeError("no LLM key configured")
    m = re.search(r"\{.*\}", text, re.S)
    if not m: raise ValueError("no JSON in the answer")
    return json.loads(m.group(0))

def ask(prompt, validate=None, temperature=0.6):
    if not (os.getenv("ANTHROPIC_API_KEY") or (os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"))):
        return None
    for model in _models():
        note = ""
        for _ in range(2):
            try: data = _call(model, prompt + note, temperature)
            except Exception as e: 
                log.warning("LLM %s failed: %s", model, str(e)[:200])
                break
            err = validate(data) if validate else None
            if err is None: return data
            note = f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED: {err}\nFix exactly that."
    return None

def understand(segs, title):
    items = [{"i": i, "text": s["text"]} for i, s in enumerate(segs)]
    data = ask(UNDERSTAND_PROMPT.format(lang=LANG_NAME, title=title) + json.dumps(items, ensure_ascii=False),
               validate=lambda d: None if isinstance(d.get("facts"), list) and d["facts"] else "no facts list",
               temperature=0.2)
    return data or {}

def check(data, items, soft):
    lines = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(lines, list) or len(lines) != len(items):
        return f"I need exactly {len(items)} lines"
    for i, x in enumerate(lines):
        if not AR.search(str(x)): return f"line {i} has no Arabic"
        if FOREIGN.search(str(x)): return f"line {i} contains English/{LANG_NAME} letters"
    long = [i for i, x in enumerate(lines) if len(str(x)) > items[i]["max_chars"] * 1.3]
    if long and not soft["done"]:
        soft["done"] = True 
        return "lines too long, shorten: " + ", ".join(f"line {i}" for i in long)
    return None

def fallback(segs, title):
    from deep_translator import GoogleTranslator
    texts = [s["text"] for s in segs] + ([title] if title else [])
    tr = GoogleTranslator(source=SRC_LANG, target="ar")
    out = [retry(lambda _a, t=t: (tr.translate(t) or "").strip(), attempts=4, delays=(5, 15, 30), what="translate") for t in texts]
    lines = out[:len(segs)]
    return {"lines": lines, "hook": random.choice(HOOKS), "title": (out[-1] if title else lines[0])[:60],
            "description": " ".join(lines[:2])[:300], "hashtags": ["حقائق", "معلومات", "هل_تعلم"], "bonus": ""}

def localize(segs, title, bonus=False):
    total_sec = int(segs[-1]["end"]) if segs else 60
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)),
              "said": s["text"]} for i, s in enumerate(segs)]
    brief = understand(segs, title) if (os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")) else {}
    rule = '"bonus": ""'
    prompt = WRITE_PROMPT.format(
        lang=LANG_NAME, topic=brief.get("topic") or title, total_sec=total_sec,
        facts=json.dumps(brief["facts"], ensure_ascii=False) if brief.get("facts") else f'(work out from texts)',
        names=json.dumps(brief.get("names") or {}, ensure_ascii=False), bonus_rule=rule
    ) + json.dumps(items, ensure_ascii=False)
    soft = {"done": False}
    data = ask(prompt, validate=lambda d: check(d, items, soft), temperature=0.7)
    if data is None:
        data = fallback(segs, title)
    data["lines"] = [str(x).strip() for x in data["lines"]]
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    
    # إضافة جملة النهاية (Outro) بشكل عشوائي
    data["end_text"] = random.choice(OUTROS)
    
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    data["facts"] = brief.get("facts") or []
    return data
