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

WRITE_PROMPT = """Write an Arabic voice-over for a short vertical video.
This is NOT a translation. Re-tell the information like a gifted Arabic storyteller.
**CRITICAL: YOU MUST FILL THE ENTIRE VIDEO. DO NOT LEAVE THE END SILENT.**
STYLE:
- VERY SIMPLE, CLEAR, SPOKEN ARABIC. Use only everyday words. No bookish or difficult vocabulary.
- ONE story with rhythm: a gripping opening, short sentences, a surprising payoff.
- Keep every fact. Never add new facts.
- Every line MUST stay within its max_chars.
- Arabic script only. No English or {lang} letters. Write numbers below eleven as words.
- Never mention the original video, the channel, or "translation".
- "hook": a curiosity-sparking Arabic line, max 6 words.
- "title": Arabic, max 60 chars. "description": two short sentences. "hashtags": 5 words without '#'.
Return ONLY JSON: {{"lines": ["..."], "hook": "...", "title": "...", "description": "...", "hashtags": ["..."]}}
BEATS:
"""

def _get_api_key():
    """البحث عن مفتاح API، مع استخدام مفتاح Groq كبديل تلقائي."""
    return os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY")

def _models():
    forced = [m.strip() for m in os.getenv("LLM_MODEL", "").split(",") if m.strip()]
    if forced: return forced
    if os.getenv("ANTHROPIC_API_KEY"): return ["claude-sonnet-5-5"]
    base = os.getenv("LLM_BASE_URL", "")
    if "groq" in base: return ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]
    return ["llama-3.3-70b-versatile"]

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
    if not api_key: raise RuntimeError("no LLM key configured")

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
    return json.loads(m.group(0)) if m else (_ for _ in ()).throw(ValueError("no JSON"))

def ask(prompt, validate=None, temperature=0.6):
    if not _get_api_key(): return None
    for model in _models():
        note = ""
        for _ in range(2):
            try: data = _call(model, prompt + note, temperature)
            except Exception as e:
                log.warning("LLM %s failed: %s", model, str(e)[:200])
                break
            err = validate(data) if validate else None
            if err is None: return data
            note = f"\n\nREJECTED: {err}\nFix and return JSON."
    return None

def understand(segs, title):
    items = [{"i": i, "text": s["text"]} for i, s in enumerate(segs)]
    data = ask(UNDERSTAND_PROMPT.format(title=title) + json.dumps(items, ensure_ascii=False),
               validate=lambda d: None if isinstance(d.get("facts"), list) and d["facts"] else "no facts", temperature=0.2)
    return data or {}

def check(data, items, soft):
    lines = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(lines, list) or len(lines) != len(items): return "wrong number of lines"
    for i, x in enumerate(lines):
        if not AR.search(str(x)): return f"line {i} has no Arabic"
        if FOREIGN.search(str(x)): return f"line {i} contains foreign letters"
    long = [i for i, x in enumerate(lines) if len(str(x)) > items[i]["max_chars"] * 1.3]
    if long and not soft["done"]:
        soft["done"] = True
        return "lines too long: " + ", ".join(str(i) for i in long)
    return None

def fallback(segs, title):
    """حل احتياطي: استخدام جوجل للترجمة الجماعية لتجنب الحظر."""
    from deep_translator import GoogleTranslator
    tr = GoogleTranslator(source=SRC_LANG, target="ar")
    texts = [s["text"] for s in segs] + ([title] if title else [])
    
    out = None
    # المحاولة 1: الترجمة الجماعية (أسرع وآمنة من الحظر)
    try:
        out = tr.translate_batch(texts)
        if not out or len(out) != len(texts):
            raise ValueError("Batch translation returned incomplete results")
        log.info("Google Translate batch succeeded")
    except Exception as e:
        log.warning("Batch translation failed (%s), falling back to individual requests with delay", str(e)[:100])
        # المحاولة 2: الترجمة الفردية مع تأخير زمني
        out = []
        try:
            for t in texts:
                out.append(tr.translate(t))
                time.sleep(1.5) # انتظار 1.5 ثانية بين كل طلب
        except Exception as e2:
            log.warning("Individual translation also failed (%s)", str(e2)[:100])
            out = [""] * len(texts) # إرجاع نصوص فارغة كحل أخير
            
    lines = out[:len(segs)]
    return {"lines": lines, "hook": random.choice(HOOKS), "title": (out[-1] if title else lines[0])[:60],
            "description": " ".join(lines[:2])[:300], "hashtags": ["حقائق", "معلومات"]}

def localize(segs, title):
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)), "said": s["text"]} for i, s in enumerate(segs)]
    brief = understand(segs, title) if _get_api_key() else {}
    prompt = WRITE_PROMPT.format(lang=LANG_NAME, topic=brief.get("topic") or title,
        facts=json.dumps(brief["facts"], ensure_ascii=False) if brief.get("facts") else f'(work out from texts)',
        names=json.dumps(brief.get("names") or {}, ensure_ascii=False)) + json.dumps(items, ensure_ascii=False)
    soft = {"done": False}
    data = ask(prompt, validate=lambda d: check(d, items, soft), temperature=0.7)
    
    if data is None:
        log.warning("LLM failed or no key provided - falling back to Google Translate")
        data = fallback(segs, title)
        
    data["lines"] = [str(x).strip() for x in data["lines"]]
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    data["end_text"] = random.choice(OUTROS)
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    return data
