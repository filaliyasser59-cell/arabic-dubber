"""Step 3: understand the foreign video, then WRITE a fresh Arabic narration in MSA (Fusha)."""
import json
import os
import random
import re
import time
import requests
from utils import log

CPS = float(os.getenv("ARABIC_CPS", "13"))
SRC_LANG = os.getenv("SRC_LANG", "hi")
AR = re.compile(r"[\u0600-\u06FF]")
FOREIGN = re.compile(r"[A-Za-z\u0900-\u097F]")
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]
OUTROS = ["إذا أعجبك الفيديو، لا تنسَ الاشتراك وتفعيل الجرس!", "اضغط لايك واشترك ليصلك كل جديد!", "هل أعجبك؟ شارك الفيديو واشترك في القناة!"]

SYSTEM = "You are a senior Arabic scriptwriter for viral short videos. You answer with one valid JSON object and nothing else."

# التعليمات الجديدة الصارمة
WRITE_PROMPT = """Write a short Arabic voice-over for a video. This is NOT a translation.
**CRITICAL RULE: YOU MUST USE MODERN STANDARD ARABIC (اللغة العربية الفصحى) ONLY.**
**STRICTLY FORBIDDEN: Do NOT use any colloquial words, dialects, or slang (لا تستخدم أي عامية أو دارجة مثل: اللي، عشان، بتاع، حاجة، كده). Use words like: الذي، لكي، خاص بـ، شيء، هكذا.**
STYLE: Simple, clear, and engaging Fusha. One story with rhythm. Keep all facts. No English letters. Write numbers as words.
"hook": an Arabic hook in Fusha (max 6 words). "title": Arabic in Fusha (max 60 chars). "description": 2 sentences. "hashtags": 5 words.
Return ONLY JSON: {{"lines": ["...", "..."], "hook": "...", "title": "...", "description": "...", "hashtags": ["..."]}}
Ensure "lines" has exactly {num_lines} items. Here are the original beats:
BEATS:
"""

def _get_api_key():
    return os.getenv("LLM_API_KEY") or os.getenv("ANTHROPIC_API_KEY") or os.getenv("GROQ_API_KEY")

def _call(prompt, temperature):
    api_key = _get_api_key()
    if not api_key: raise RuntimeError("No API key found! Please add GROQ_API_KEY to GitHub Secrets.")

    if os.getenv("ANTHROPIC_API_KEY"):
        r = requests.post("https://api.anthropic.com/v1/messages", 
                          headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}, 
                          json={"model": "claude-3-5-sonnet-20240620", "max_tokens": 4000, "temperature": temperature, "system": SYSTEM, "messages": [{"role": "user", "content": prompt}]}, 
                          timeout=150)
        r.raise_for_status()
        text = r.json()["content"][0]["text"]
    else:
        url = "https://api.groq.com/openai/v1/chat/completions"
        r = requests.post(url, 
                          headers={"Authorization": f"Bearer {api_key}"}, 
                          json={"model": "openai/gpt-oss-120b", "temperature": temperature, "max_tokens": 4000, "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}], "response_format": {"type": "json_object"}}, 
                          timeout=150)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
        
    m = re.search(r"\{.*\}", text, re.S)
    if not m: raise ValueError(f"LLM did not return valid JSON.")
    return json.loads(m.group(0))

def localize(segs, title):
    items = [{"i": i, "said": s["text"]} for i, s in enumerate(segs)]
    prompt = WRITE_PROMPT.format(num_lines=len(segs)) + json.dumps(items, ensure_ascii=False)
    
    log.info("Asking Groq LLM to write the script in MSA (Fusha)...")
    data = _call(prompt, 0.7)
        
    data["lines"] = [str(x).strip() for x in data.get("lines", [])]
    if not data["lines"]: raise RuntimeError("LLM returned empty lines")
    
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    data["end_text"] = random.choice(OUTROS)
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    
    log.info("Groq LLM successfully generated the Arabic MSA script.")
    return data
