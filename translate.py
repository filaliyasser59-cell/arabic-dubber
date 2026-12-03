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
LANG_NAME = {"hi": "Hindi", "en": "English", "ur": "Urdu"}.get(SRC_LANG, SRC_LANG)
AR = re.compile(r"[\u0600-\u06FF]")
FOREIGN = re.compile(r"[A-Za-z\u0900-\u097F]")
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]
OUTROS = ["إذا أعجبك الفيديو، لا تنسَ الاشتراك وتفعيل الجرس!", "اضغط لايك واشترك ليصلك كل جديد!", "هل أعجبك؟ شارك الفيديو واشترك في القناة!"]

SYSTEM = "You are a senior Arabic scriptwriter for viral short videos. You answer with one valid JSON object and nothing else."

UNDERSTAND_PROMPT = """Prepare facts for a scriptwriter. Repair transcript errors. Return ONLY JSON:
{{"topic": "...", "facts": ["..."], "names": {{"latin": "arabic"}}}}
TITLE: {title}
SEGMENTS:
"""

# تم تبسيط هذا الجزء جداً لضمان أن الذكاء الاصطناعي يرد بصيغة JSON صحيحة
WRITE_PROMPT = """Write a short Arabic voice-over for a video. This is NOT a translation.
STYLE: Simple spoken Arabic. One story with rhythm. Keep all facts. No English letters. Write numbers as words.
"hook": an Arabic hook (max 6 words). "title": Arabic (max 60 chars). "description": 2 sentences. "hashtags": 5 words.
Return ONLY JSON: {{"lines": ["...", "..."], "hook": "...", "title": "...", "description": "...", "hashtags": ["..."]}}
Ensure "lines" has exactly {num_lines} items. Here are the original beats:
BEATS:
"""

def _get_api_key():
    return os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY")

def _models():
    forced = [m.strip() for m in os.getenv("LLM_MODEL", "").split(",") if m.strip()]
    if forced: return forced
    if os.getenv("ANTHROPIC_API_KEY"): return ["claude-3-5-sonnet-20240620"]
    return ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"] # موديلات Groq المجانية

def _post(url, headers, payload):
    for i in range(4):
        r = requests.post(url, headers=headers, json=payload, timeout=150)
        if r.status_code in (429, 500, 502, 503, 504) and i < 3:
            time.sleep(min(60, 6 * 2 ** i) + random.uniform(0, 2))
            continue
        return r
    return r

def _call(model, prompt, temperature):
    api_key = _get_api_key()
    if not api_key: raise RuntimeError("No API key found (LLM_API_KEY, GROQ_API_KEY, etc.)")

    if os.getenv("ANTHROPIC_API_KEY"):
        r = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                  {"model": model, "max_tokens": 4000, "temperature": temperature, "system": SYSTEM,
                   "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = r.json()["content"][0]["text"]
    else:
        url = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1").rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + api_key}
        body = {"model": model, "temperature": temperature, "max_tokens": 4000,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        r = _post(url, headers, {**body, "response_format": {"type": "json_object"}})
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    
    m = re.search(r"\{.*\}", text, re.S)
    return json.loads(m.group(0)) if m else (_ for _ in ()).throw(ValueError("no JSON in answer"))

def ask(prompt, validate=None, temperature=0.6):
    if not _get_api_key():
        log.error("No LLM API key provided in GitHub Secrets!")
        return None
    
    for model in _models():
        note = ""
        for attempt in range(2):
            try: 
                data = _call(model, prompt + note, temperature)
                log.info("LLM (%s) answered successfully.", model)
            except Exception as e:
                log.error("LLM %s failed: %s", model, str(e))
                break
            err = validate(data) if validate else None
            if err is None: return data
            log.warning("LLM answer rejected: %s", err)
            note = f"\n\nREJECTED: {err}\nFix and return JSON."
    return None

def fallback(segs, title):
    """If LLM fails, we MUST NOT return empty strings. We raise an error so we know."""
    log.error("Falling back to Google Translate. This might get blocked by GitHub IPs.")
    try:
        from deep_translator import GoogleTranslator
        tr = GoogleTranslator(source=SRC_LANG, target="ar")
        texts = [s["text"] for s in segs] + ([title] if title else [])
        out = tr.translate_batch(texts)
        if not out or len(out) != len(texts):
            raise ValueError("Google returned incomplete data")
        lines = out[:len(segs)]
        return {"lines": lines, "hook": random.choice(HOOKS), "title": (out[-1] if title else lines[0])[:60],
                "description": " ".join(lines[:2])[:300], "hashtags": ["حقائق", "معلومات"]}
    except Exception as e:
        raise RuntimeError(f"CRITICAL: LLM failed AND Google Translate failed. Reason: {str(e)}")

def localize(segs, title):
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)), "said": s["text"]} for i, s in enumerate(segs)]
    
    # نرسل التعليمات المبسطة مع عدد الأسطر المطلوبة
    prompt = WRITE_PROMPT.format(num_lines=len(segs)) + json.dumps(items, ensure_ascii=False)
    
    data = ask(prompt, temperature=0.7)
    
    if data is None:
        data = fallback(segs, title)
        
    data["lines"] = [str(x).strip() for x in data.get("lines", [])]
    if not data["lines"]:
        raise RuntimeError("LLM returned an empty list of lines.")
        
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    data["end_text"] = random.choice(OUTROS)
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    return data
