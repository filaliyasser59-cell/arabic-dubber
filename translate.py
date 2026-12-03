"""Step 3: understand the foreign video, then WRITE a fresh Arabic narration for it (not a translation).

Two LLM passes:
  1. understand: repair the speech-to-text mistakes and extract the real facts + the Arabic spelling of every name;
  2. write: a professional Arabic voice-over script that keeps every fact but tells it in its own words,
     split into the same timed beats as the video so the dub stays in sync.
Free Google Translate stays as a last-resort fallback (literal, much weaker)."""
import json
import os
import random
import re
import time

import requests

from utils import log, retry

CPS = float(os.getenv("ARABIC_CPS", "13"))      # Arabic characters the voice speaks per second
SRC_LANG = os.getenv("SRC_LANG", "hi")
LANG_NAME = {"hi": "Hindi", "en": "English", "ur": "Urdu", "es": "Spanish", "fr": "French"}.get(SRC_LANG, SRC_LANG)
AR = re.compile(r"[\u0600-\u06FF]")
FOREIGN = re.compile(r"[A-Za-z\u0900-\u097F]")  # Latin / Devanagari left in a line the Arabic voice has to read
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]

SYSTEM = ("You are a senior Arabic scriptwriter for viral short videos (TikTok, Reels, Shorts). "
          "You answer with one valid JSON object and nothing else.")

UNDERSTAND_PROMPT = """Prepare the facts of a short video for a scriptwriter.
Below are the title and the speech-to-text transcript ({lang}) of a short "facts" video, cut into timed segments.
The transcript contains recognition mistakes (wrong words, broken names): repair them using the title and common sense.
Return ONLY JSON:
{{"topic": "what the video is about, one English sentence",
 "facts": ["every distinct fact or claim in clear English, in the order told; numbers and names exact; skip filler such as 'follow for more'"],
 "names": {{"name or term as in the video (Latin letters)": "its usual Arabic spelling, or the Arabic word when one exists"}},
 "unsure": ["parts of the transcript that look wrong or unclear (may be empty)"]}}
TITLE: {title}
SEGMENTS:
"""

WRITE_PROMPT = """Write the Arabic voice-over for a short vertical video.
This is NOT a translation. Re-tell the information in your own words, the way a gifted Arabic storyteller would, so
it feels written by a native creator for an Arab audience.

VIDEO BRIEF
topic: {topic}
facts (the only information you may use, keep every one of them): {facts}
Arabic spelling of names: {names}

BEATS: the video is cut into timed beats. For each beat you get its index i, its length in seconds, max_chars (the
most Arabic characters the voice can say in that time, spaces included) and what the original said ({lang}, only a
hint for what is on screen at that moment - do not translate it word by word).
Write exactly ONE Arabic line per beat, same order.

STYLE
- Simple, clear, spoken Arabic that every Arab viewer understands at once (light Modern Standard, no bookish words).
  Never literal, never stiff, no phrase that sounds machine-translated.
- The lines together are ONE story with rhythm: a gripping opening line, short punchy sentences, a surprising payoff.
  Link lines naturally (لكن، والأغرب، السبب؟ ...). Vary how lines start. At most two direct-address phrases such as
  "هل تعلم" / "تخيل".
- Keep every fact, number and name. Never add facts that are not in the list. If a line is too long, shorten the
  wording instead of dropping a fact.
- Every line stays within its max_chars.
- Arabic script only: no English or {lang} letters, no transliteration junk. Use the spellings above for names.
  Write numbers below eleven as words.
- Use commas, periods and question marks: the captions break on them.
- Never mention the original video, the channel, translation or "the video".
- "hook": a curiosity-sparking Arabic opening line, max 6 words, not a copy of line 1.
- "title": Arabic, max 60 characters, no emoji. "description": two short Arabic sentences.
- "hashtags": 5 short words (Arabic or English) without '#', use _ instead of spaces.
- {bonus_rule}
Return ONLY JSON: {{"lines": ["..."], "hook": "...", "title": "...", "description": "...", "hashtags": ["..."], "bonus": "..."}}
BEATS:
"""


# ---------------------------------------------------------------- LLM access
def _models():
    forced = [m.strip() for m in os.getenv("LLM_MODEL", "").split(",") if m.strip()]
    if forced:
        return forced
    if os.getenv("ANTHROPIC_API_KEY"):
        return ["claude-sonnet-5-5"]
    base = os.getenv("LLM_BASE_URL", "")
    if "groq" in base:
        return ["openai/gpt-oss-120b", "llama-3.3-70b-versatile"]    # tried in this order
    if "googleapis" in base:
        return ["gemini-2.5-flash"]
    return ["llama-3.3-70b-versatile"]


def _post(url, headers, payload):
    """POST with retries on rate limits / server errors (honours Retry-After)."""
    for i in range(4):
        r = requests.post(url, headers=headers, json=payload, timeout=150)
        if r.status_code in (429, 500, 502, 503, 504) and i < 3:
            try:
                wait = float(r.headers.get("retry-after") or 0)
            except ValueError:
                wait = 0
            wait = min(60, wait or 6 * 2 ** i)
            log.warning("LLM busy (%d) - waiting %.0f s", r.status_code, wait)
            time.sleep(wait + random.uniform(0, 2))
            continue
        return r
    return r


def _call(model, prompt, temperature):
    """One request -> parsed JSON object. Anthropic (ANTHROPIC_API_KEY) or any OpenAI-compatible API
    (LLM_API_KEY + LLM_BASE_URL: Groq, Gemini...)."""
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
        extras = {"response_format": {"type": "json_object"}}
        if "gpt-oss" in model:
            extras["reasoning_effort"] = "low"
        r = _post(url, headers, {**body, **extras})
        if r.status_code == 400:                    # this model/provider does not know the extras: plain request
            r = _post(url, headers, body)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"] or ""
    else:
        raise RuntimeError("no LLM key configured")
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in the answer")
    return json.loads(m.group(0))


def ask(prompt, validate=None, temperature=0.6):
    """Validated JSON from the first model that gives a usable answer (2 tries per model, the second one with the
    reason for the rejection). None when nothing works or no key is set."""
    if not (os.getenv("ANTHROPIC_API_KEY") or (os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"))):
        return None
    for model in _models():
        note = ""
        for _ in range(2):
            try:
                data = _call(model, prompt + note, temperature)
            except Exception as e:  # noqa: BLE001
                log.warning("LLM %s failed: %s", model, str(e)[:200])
                break                               # next model
            err = validate(data) if validate else None
            if err is None:
                log.info("LLM %s answered", model)
                return data
            log.warning("LLM %s answer rejected: %s", model, err)
            note = f"\n\nYOUR PREVIOUS ANSWER WAS REJECTED: {err}\nFix exactly that and return the complete JSON again."
    return None


# ---------------------------------------------------------------- the two passes
def understand(segs, title):
    """Pass 1: {"topic", "facts", "names"} (empty dict when it fails - pass 2 then works from the raw transcript)."""
    items = [{"i": i, "text": s["text"]} for i, s in enumerate(segs)]
    data = ask(UNDERSTAND_PROMPT.format(lang=LANG_NAME, title=title) + json.dumps(items, ensure_ascii=False),
               validate=lambda d: None if isinstance(d.get("facts"), list) and d["facts"] else "no facts list",
               temperature=0.2)
    return data or {}


def check(data, items, soft):
    """Reason to reject the written script, or None when it is good."""
    lines = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(lines, list) or len(lines) != len(items):
        return f"I need exactly {len(items)} lines (one per beat) but got {len(lines) if isinstance(lines, list) else 0}"
    for i, x in enumerate(lines):
        x = str(x).strip()
        if not AR.search(x):
            return f"line {i} has no Arabic text"
        if FOREIGN.search(x):
            return f"line {i} contains English/{LANG_NAME} letters - write Arabic script only"
    long = [i for i, x in enumerate(lines) if len(str(x)) > items[i]["max_chars"] * 1.3]
    if long and not soft["done"]:
        soft["done"] = True                         # only worth one round trip: the dubber can speed up a bit
        return "these lines are too long for their beat, shorten them: " + ", ".join(
            f"line {i} (max_chars {items[i]['max_chars']})" for i in long)
    return None


def fallback(segs, title):
    """No LLM key / LLM failed: free translators line by line (Google first, then MyMemory), slowly and with retries,
    because shared GitHub servers hit the free rate limits easily. A Groq key avoids all of this - and gives a real
    script instead of a literal translation."""
    from deep_translator import GoogleTranslator, MyMemoryTranslator
    texts = [s["text"] for s in segs] + ([title] if title else [])
    out = None
    for name, make in (("Google", lambda: GoogleTranslator(source=SRC_LANG, target="ar")),
                       ("MyMemory", lambda: MyMemoryTranslator(source=f"{SRC_LANG}-IN" if SRC_LANG == "hi" else SRC_LANG,
                                                               target="ar-SA"))):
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
    """-> {"lines": [one Arabic line per segment], "hook", "title", "description", "hashtags", "bonus", "facts"}"""
    items = [{"i": i, "sec": round(s["end"] - s["start"], 1), "max_chars": max(14, int((s["end"] - s["start"]) * CPS)),
              "said": s["text"]} for i, s in enumerate(segs)]
    brief = understand(segs, title) if (os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")) else {}
    rule = ('"bonus": one extra related fact in ONE Arabic sentence, only if you are certain it is true, else "".'
            if bonus else '"bonus": always "".')
    prompt = WRITE_PROMPT.format(
        lang=LANG_NAME, topic=brief.get("topic") or title,
        facts=json.dumps(brief["facts"], ensure_ascii=False) if brief.get("facts")
        else f'(not prepared - work out the facts yourself from the "said" texts and the title: {title})',
        names=json.dumps(brief.get("names") or {}, ensure_ascii=False), bonus_rule=rule
    ) + json.dumps(items, ensure_ascii=False)
    soft = {"done": False}
    data = ask(prompt, validate=lambda d: check(d, items, soft), temperature=0.7)
    if data is None:
        log.warning("no usable script from the LLM - falling back to a literal Google Translate")
        data = fallback(segs, title)
    data["lines"] = [str(x).strip() for x in data["lines"]]
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    data["bonus"] = str(data.get("bonus") or "").strip() if bonus else ""
    data["facts"] = brief.get("facts") or []
    return data
