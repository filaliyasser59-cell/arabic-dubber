"""Step 3: Hindi -> Arabic *rewrite* (LLM recreates facts in its own professional voice, not literal translation) + hook/title/hashtags."""
import json
import os
import random
import re
import time

import requests

from utils import log, retry

CPS = float(os.getenv("ARABIC_CPS", "13"))
AR = re.compile(r"[\u0600-\u06FF]")
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]

PROMPT = """You are a professional Arabic content creator making a "facts" Short video from a Hindi video transcript.
Your job is NOT to translate. Understand the Hindi facts and RECREATE them in your own professional Arabic voice.

Video title: {title}
Input: JSON list of Hindi speech segments: index i, seconds, max_chars budget, Hindi text.

For EACH segment write one Arabic line that:
- Conveys the same fact/idea, but rephrased in fresh, natural, professional Modern Standard Arabic
- Sounds like an original Arabic creator wrote it — not like a machine translation
- Paraphrases, restructures, picks better words — no awkward literal phrasing
- Fits within max_chars (stays in the time window) — shorten wording but never drop a fact
- Keeps proper names, numbers and units exact
- Reads as part of ONE cohesive Arabic script (not disconnected lines)
- IMPORTANT: return EXACTLY the same number of lines as input segments, in the same order.

Also produce:
- "hook": a curiosity-sparking Arabic opening line, max 7 words, grounded in the content
- "title": Arabic, max 60 characters, no emoji
- "description": two short Arabic sentences
- "hashtags": 5 short words (Arabic or English, no '#', use _ for spaces)
- {bonus_rule}

Return ONLY JSON:
{{"lines": [...], "hook": "...", "title": "...", "description": "...", "hashtags": [...], "bonus": "..."}}
SEGMENTS:
"""


def llm_json(prompt):
    """Anthropic (ANTHROPIC_API_KEY) or any OpenAI-compatible API (LLM_API_KEY + LLM_BASE_URL: Groq, Gemini...)."""
    try:
        if os.getenv("ANTHROPIC_API_KEY"):
            r = requests.post("https://api.anthropic.com/v1/messages", timeout=120,
                              headers={"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                              json={"model": os.getenv("LLM_MODEL", "claude-sonnet-5-5"), "max_tokens": 4000,
                                    "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            text = r.json()["content"][0]["text"]
        elif os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"):
            r = requests.post(os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions", timeout=120,
                              headers={"Authorization": "Bearer " + os.environ["LLM_API_KEY"]},
                              json={"model": os.getenv("LLM_MODEL", "llama-3.3-70b-versatile"), "temperature": 0.4,
                                    "max_tokens": 4000,
                                    "messages": [{"role": "user", "content": prompt}]})
            r.raise_for_status()
            text = r.json()["choices"][0]["message"]["content"]
        else:
            return None
        return json.loads(re.search(r"\{.*\}", text, re.S).group(0))
    except Exception as e:  # noqa: BLE001
        log.warning("LLM translation failed: %s", str(e)[:200])
        return None


def fallback(segs, title):
    """No LLM key: free translators line by line (Google first, then MyMemory)."""
    from deep_translator import GoogleTranslator, MyMemoryTranslator
    texts = [s["text"] for s in segs] + ([title] if title else [])
    out = None
    for name, make in (("Google", lambda: GoogleTranslator(source="hi", target="ar")),
                       ("MyMemory", lambda: MyMemoryTranslator(source="hi-IN", target="ar-SA"))):
        try:
            tr, out = make(), []
            for t in texts:
                out.append(retry(lambda _a, t=t: (tr.translate(t) or "").strip(), attempts=4, delays=(5, 15, 30),
                                 what=f"{name} translate"))
                time.sleep(1.0)
            break
        except Exception as e:  # noqa: BLE001
            log.warning("%s translator failed (%s) - trying the next one", name, str(e)[:100])
            out = None
    if out is None:
        raise RuntimeError("free translators are rate-limited - add a free GROQ_API_KEY / LLM_API_KEY (see README)")
    lines, t = out[:len(segs)], (out[len(segs)] if title else "")
    return {"lines": lines, "hook": random.choice(HOOKS), "title": (t or lines[0])[:60],
            "description": " ".join(lines[:2])[:300], "hashtags": ["حقائق", "معلومات", "هل_تعلم"], "bonus": ""}


def localize(segs, title, bonus=False):
    """-> {"lines": [one rewritten Arabic line per segment], "hook", "title", "description", "hashtags", "bonus"}"""
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)),
              "hindi": s["text"]} for i, s in enumerate(segs)]
    rule = ('"bonus": one extra related fact in ONE Arabic sentence, only if you are certain it is true, else "".'
            if bonus else '"bonus": always "".')
    data = llm_json(PROMPT.format(title=title, bonus_rule=rule) + json.dumps(items, ensure_ascii=False))
    ok = (data and isinstance(data.get("lines"), list) and len(data["lines"]) == len(segs)
          and all(AR.search(str(x)) for x in data["lines"]))
    if not ok:
        log.warning("LLM result missing or invalid - falling back to Google Translate")
        data = fallback(segs, title)
    data["lines"] = [str(x).strip() for x in data["lines"]]
    data["hook"] = str(data.get("hook") or random.choice(HOOKS)).strip()[:70]
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    data["bonus"] = str(data.get("bonus") or "").strip() if bonus else ""
    return data
