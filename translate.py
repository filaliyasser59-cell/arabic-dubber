"""Step 3: understand the foreign video, then WRITE a fresh Arabic narration for it (not a translation)."""
import json
import os
import random
import re
import time
import requests
from utils import log

CPS = float(os.getenv("ARABIC_CPS", "13"))
SRC_LANG = os.getenv("SRC_LANG", "hi")
LANG_NAME = {"hi": "Hindi", "en": "English", "ur": "Urdu"}.get(SRC_LANG, SRC_LANG)
AR = re.compile(r"[\u0600-\u06FF]")
FOREIGN = re.compile(r"[A-Za-z\u0900-\u097F]")
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]
OUTROS = ["إذا أعجبك الفيديو، لا تنسَ الاشتراك وتفعيل الجرس!", "اضغط لايك واشترك ليصلك كل جديد!", "هل أعجبك؟ شارك الفيديو واشترك في القناة!"]

SYSTEM = "You are a senior Arabic scriptwriter for viral short videos. You answer with one valid JSON object and nothing else."

WRITE_PROMPT = """Write a short Arabic voice-over for a video. This is NOT a translation.
STYLE: Simple spoken Arabic. One story with rhythm. Keep all facts. No English letters. Write numbers as words.
"hook": an Arabic hook (max 6 words). "title": Arabic (max 60 chars). "description": 2 sentences. "hashtags": 5 words.
Return ONLY JSON: {{"lines": ["...", "..."], "hook": "...", "title": "...", "description": "...", "hashtags": ["..."]}}
Ensure "lines" has exactly {num_lines} items. Here are the original beats:
BEATS:
"""

def _get_api_key():
    return os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY")

def _post(url, headers, payload):
    for i in range(4):
        r = requests.post(url, headers=headers, json=payload, timeout=150)
        if r.status_code in (429, 500, 502, 503, 504) and i < 3:
            time.sleep(min(60, 6 * 2 ** i) + random.uniform(0, 2))
            continue
        return r
    return r

def _call(prompt, temperature):
    api_key = _get_api_key()
    if not api_key: 
        raise RuntimeError("No API key found! Please add GROQ_API_KEY to GitHub Secrets.")

    if os.getenv("ANTHROPIC_API_KEY"):
        r = _post("https://api.anthropic.com/v1/messages",
                  {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                  {"model": "claude-3-5-sonnet-20240620", "max_tokens": 4000, "temperature": temperature, "system": SYSTEM,
                   "messages": [{"role": "user", "content": prompt}]})
        if r.status_code != 200:
            raise RuntimeError(f"Anthropic API Error {r.status_code}: {r.text}")
        text = r.json()["content"][0]["text"]
    else:
        # نجبره على استخدام Groq والموديل الصحيح
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {"Authorization": "Bearer " + api_key}
        body = {"model": "llama-3.3-70b-versatile", "temperature": temperature, "max_tokens": 4000,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]}
        
        r = _post(url, headers, {**body, "response_format": {"type": "json_object"}})
        
        # إذا فشل الطلب، اطبع الخطأ الحقيقي من Groq
        if r.status_code != 200:
            raise RuntimeError(f"Groq API Error {r.status_code}: {r.text}")
            
        text = r.json()["choices"][0]["message"]["content"] or ""
    
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError(f"LLM did not return valid JSON. Response was: {text[:200]}")
    return json.loads(m.group(0))

def localize(segs, title):
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)), "said": s["text"]} for i, s in enumerate(segs)]
    
    prompt = WRITE_PROMPT.format(num_lines=len(segs)) + json.dumps(items, ensure_ascii=False)
    
    log.info("Asking Groq LLM to write the script...")
    
    # إذا فشل الذكاء الاصطناعي، سيرفع الخطأ الحقيقي هنا بدلاً من اللجوء لجوجل
    data = _call(prompt, temperature=0.7)
        
    data["lines"] = [str(x).strip() for x in data.get("lines", [])]
    if not data["lines"]:
        raise RuntimeError("LLM returned an empty list of lines. Try running the workflow again.")
        
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    data["end_text"] = random.choice(OUTROS)
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    
    log.info("Groq LLM successfully generated the Arabic script.")
    return data
