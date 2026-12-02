"""Step 3: Hindi speech -> a NEW Arabic voice-over script (an LLM understands the video and rewrites it, no literal
translation) + hook/title/hashtags. Free word-by-word translators are only used if ALLOW_FALLBACK=1."""
import json
import os
import random
import re
import time

import requests

from utils import log, retry

CPS = float(os.getenv("ARABIC_CPS", "13"))      # Arabic characters the voice speaks per second
AR = re.compile(r"[\u0600-\u06FF]")
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200d]")
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]

PROMPT = """You are a professional Arabic scriptwriter for viral short "facts" videos (YouTube Shorts).
Below is the Hindi speech of a source video, cut into timed segments (index i, seconds, max_chars budget, Hindi text).
The text comes from automatic speech recognition, so it can contain mistakes: use the whole video to work out what
the speaker really means. Video title: {title}

YOUR JOB IS NOT TO TRANSLATE. First understand what the video says, then write a brand-new Arabic voice-over script
that a native Arabic presenter would say, in your own words:
- Keep every fact, name, number and unit and the overall idea. Never invent facts, never drop a fact.
- Do NOT follow the Hindi word order or sentence shape. Rephrase completely: vivid, natural, easy Modern Standard
  Arabic, short punchy sentences, good rhythm, curiosity - like the best Arabic facts channels.
- Line 0 must open with a strong attention-grabbing sentence that already carries the first fact. When the content
  allows it, finish with a satisfying closing line.
- Treat the segments as ONE continuous story: the lines must flow into each other, avoid repeating the same
  opening words, and every line must read naturally and be fully understandable.
- Exactly one Arabic line per input segment, same order. Each line must be speakable in its time: stay within
  max_chars (shorter is better). Move or merge small details between neighbouring lines if that helps the flow.
- Write numbers as digits. No emoji, no hashtags, no brackets, no English words except unavoidable proper names.
  Do not add vowel marks unless a word would otherwise be mispronounced.
- "understanding": ONE short Arabic sentence stating what the video is about (used to check your work).
- "hook": a curiosity-sparking Arabic line shown on screen at the start, max 7 words, specific to this video,
  not generic, based only on the video content.
- "title": Arabic, max 60 characters, no emoji. "description": two short Arabic sentences.
- "hashtags": 5 short words (Arabic or English) without '#', use _ instead of spaces.
- {bonus_rule}
Return ONLY JSON:
{{"understanding": "...", "lines": [...], "hook": "...", "title": "...", "description": "...", "hashtags": [...], "bonus": "..."}}
SEGMENTS:
"""


# ---------------------------------------------------------------- LLM providers
def _post(url, headers, body):
    r = requests.post(url, headers=headers, json=body, timeout=150)
    if r.status_code >= 400:
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
    return r.json()


def _anthropic(prompt):
    model = (os.getenv("ANTHROPIC_MODEL")
             or (os.getenv("LLM_MODEL") if not os.getenv("LLM_BASE_URL") else "")
             or "claude-sonnet-5-5")
    data = _post("https://api.anthropic.com/v1/messages",
                 {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"},
                 {"model": model, "max_tokens": 4000, "messages": [{"role": "user", "content": prompt}]})
    return data["content"][0]["text"]


def _openai_like(base_url, key, model):
    def call(prompt):
        data = _post(base_url.rstrip("/") + "/chat/completions", {"Authorization": "Bearer " + key},
                     {"model": model, "temperature": 0.6, "messages": [{"role": "user", "content": prompt}]})
        return data["choices"][0]["message"]["content"]
    return call


def _providers():
    """Anthropic, any OpenAI-compatible API (LLM_API_KEY + LLM_BASE_URL: Gemini...) and Groq (GROQ_API_KEY)."""
    out = []
    if os.getenv("ANTHROPIC_API_KEY"):
        out.append(("Anthropic", _anthropic))
    if os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"):
        out.append(("LLM_BASE_URL", _openai_like(os.environ["LLM_BASE_URL"], os.environ["LLM_API_KEY"],
                                                  os.getenv("LLM_MODEL") or "llama-3.3-70b-versatile")))
    if os.getenv("GROQ_API_KEY"):
        out.append(("Groq", _openai_like("https://api.groq.com/openai/v1", os.environ["GROQ_API_KEY"],
                                          os.getenv("GROQ_MODEL") or "llama-3.3-70b-versatile")))
    return out


def llm_json(prompt):
    """First provider that returns valid JSON wins. None if there is no key or every provider failed."""
    for name, call in _providers():
        try:
            text = call(prompt)
            return json.loads(re.search(r"\{.*\}", text, re.S).group(0))
        except Exception as e:  # noqa: BLE001
            log.warning("LLM script (%s) failed: %s", name, str(e)[:250])
    return None


# ---------------------------------------------------------------- fallback (word-by-word, poor quality)
def fallback(segs, title):
    """Free translators line by line (Google first, then MyMemory). The result is a LITERAL translation that often
    sounds wrong in Arabic, so it only runs when ALLOW_FALLBACK=1."""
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
        raise RuntimeError("free translators are rate-limited - add a free GROQ_API_KEY (see README)")
    lines, t = out[:len(segs)], (out[len(segs)] if title else "")
    return {"lines": lines, "hook": random.choice(HOOKS), "title": (t or lines[0])[:60],
            "description": " ".join(lines[:2])[:300], "hashtags": ["حقائق", "معلومات", "هل_تعلم"], "bonus": ""}


# ---------------------------------------------------------------- main entry
def _valid(data, n):
    return (bool(data) and isinstance(data.get("lines"), list) and len(data["lines"]) == n
            and all(AR.search(str(x)) for x in data["lines"]))


def _too_long(data, items):
    return [i for i, (x, it) in enumerate(zip(data["lines"], items)) if len(str(x)) > it["max_chars"] * 1.35]


def _tidy(s):
    return re.sub(r"\s+", " ", EMOJI.sub("", str(s))).replace("#", "").strip()


def localize(segs, title, bonus=False):
    """-> {"lines": [one Arabic line per segment], "hook", "title", "description", "hashtags", "bonus"}"""
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)),
              "hindi": s["text"]} for i, s in enumerate(segs)]
    rule = ('"bonus": one extra related fact in ONE Arabic sentence, only if you are certain it is true, else "".'
            if bonus else '"bonus": always "".')
    base = PROMPT.format(title=title or "-", bonus_rule=rule) + json.dumps(items, ensure_ascii=False)
    prompt, data = base, None
    for attempt in range(2):
        cand = llm_json(prompt)
        if not _valid(cand, len(segs)):
            log.warning("LLM script missing or invalid (attempt %d/2)", attempt + 1)
            continue
        data = cand
        long = _too_long(cand, items)
        if not long:
            break
        log.warning("lines too long for their time: %s - asking for a tighter version", long)
        prompt = (base + "\n\nYour previous script had lines that are too long for their time (indexes "
                  + ", ".join(map(str, long)) + "). Write ALL the lines again, tighter where needed, keeping every fact. "
                  "Return ONLY the JSON. Previous lines:\n" + json.dumps(cand["lines"], ensure_ascii=False))
    if data is None:
        if os.getenv("ALLOW_FALLBACK") != "1":
            raise RuntimeError("no LLM script available (add GROQ_API_KEY, LLM_API_KEY+LLM_BASE_URL or "
                               "ANTHROPIC_API_KEY, or set ALLOW_FALLBACK=1 to accept a literal Google translation)")
        log.warning("no LLM script - using the literal Google Translate fallback (lower quality)")
        data = fallback(segs, title)
    if data.get("understanding"):
        log.info("script is about: %s", str(data["understanding"])[:200])
    data["lines"] = [_tidy(x) for x in data["lines"]]
    data["hook"] = _tidy(data.get("hook") or random.choice(HOOKS))[:70]
    data["title"] = _tidy(data.get("title") or data["hook"])[:65]
    data["description"] = _tidy(data.get("description") or "")
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    data["bonus"] = _tidy(data.get("bonus") or "") if bonus else ""
    return data
