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

CPS = float(os.getenv("ARABIC_CPS", "15"))      # Arabic characters the voice speaks per second (calibrates the script length)
SRC_LANG = os.getenv("SRC_LANG", "hi")
LANG_NAME = {"hi": "Hindi", "en": "English", "ur": "Urdu", "es": "Spanish", "fr": "French"}.get(SRC_LANG, SRC_LANG)
AR = re.compile(r"[\u0600-\u06FF]")
FOREIGN = re.compile(r"[A-Za-z\u0900-\u097F]")  # Latin / Devanagari left in a line the Arabic voice has to read
SUBSCRIBE = re.compile(r"اشترك|اشتركوا|الاشتراك|اشتراك")
HOOKS = ["حقيقة ستصدمك!", "هل كنت تعلم هذا؟", "معلومة لن تصدقها!", "شاهد حتى النهاية!"]

# closing "like + subscribe" lines: the LLM writes a fresh one every time; these are the fallback (also random)
CTAS = [
    "إذا أعجبك ما سمعت فاضغط إعجاب واشترك في القناة، فغداً حقيقة أغرب بانتظارك!",
    "لا تذهب قبل أن تضغط لايك وتشترك، فأمامنا الكثير من الحقائق المدهشة.",
    "هل أدهشتك هذه المعلومة؟ اضغط إعجاب واشترك حتى تصلك الحقيقة التالية.",
    "ساعدنا بإعجاب سريع واشتراك في القناة، وسنهديك معلومة تصدمك في كل مرة.",
    "اشترك الآن وفعّل الجرس، وكن أول من يعرف الحقائق الجديدة!",
    "أعجبك ما شاهدت؟ لايك واشتراك، ولنا لقاء مع حقيقة أخرى لن تصدقها.",
    "شكراً لمشاهدتك، اضغط زر الاشتراك وضع إعجاباً ليصلك المزيد من الأسرار.",
    "هناك الكثير من الأسرار بانتظارك، فاشترك في القناة ولا تنسَ الإعجاب!",
]
CTA_STYLES = [
    "warm and friendly, like talking to a close friend",
    "playful, with a touch of light humour",
    "a curious teaser: promise the next video is even crazier, then ask",
    "short and punchy",
    "a grateful thank-you for watching, then the ask",
    "a friendly challenge to the viewer (e.g. 'if this surprised you...')",
    "a storyteller's closing line that flows from THIS video's topic into the ask",
    "start with a question to the viewer, then the ask",
]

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

WRITE_PROMPT = """Write the Arabic voice-over for a short vertical video that lasts {seconds} seconds.
This is NOT a translation. Re-tell the information in your own words, the way a gifted Arabic storyteller would, so
it feels written by a native creator for an Arab audience.

VIDEO BRIEF
topic: {topic}
facts (keep every one of them, in this order): {facts}
Arabic spelling of names: {names}

LENGTH - the most important rule. The narration is spoken from the very first second to the very last one, with NO
silent stretch. Write between {min_chars} and {max_chars} Arabic characters in total (spaces included), aim for about
{target_chars}. Count carefully: a script that is too short leaves half of the video without a voice.
To fill the time, tell the story richly: explain why the fact matters, describe it vividly, ask short rhetorical
questions, build suspense, compare, and finish with a punchy recap. You may add well-known background ONLY when you
are 100% sure it is true. Never invent numbers, dates, names, quotes or statistics that are not in the facts.

STYLE
- Simple, clear, spoken Arabic every Arab viewer understands at once (light Modern Standard, no bookish words).
  Never literal, never stiff, nothing that sounds machine-translated.
- ONE story with rhythm: a gripping opening sentence, short punchy sentences (max 14 words each), a surprising payoff.
  Link sentences naturally (لكن، والأغرب، السبب؟ ...). Vary how sentences start. At most two direct-address phrases
  such as "هل تعلم" / "تخيل".
- Arabic script only: no English or {lang} letters, no transliteration junk. Use the spellings above for names.
  Write numbers below eleven as words.
- Use commas, periods and question marks: the captions break on them.
- Never mention the original video, the channel, translation or "the video".
- NO like / subscribe / follow request inside "sentences": the closing call to action is a separate field.

FIELDS
- "sentences": list of the spoken sentences, in order (usually 8-30).
- "cta": ONE closing spoken line (8-18 words) asking the viewer to like and subscribe; it must contain a form of the
  word "اشترك". Style for THIS video: {cta_style}. It must feel fresh and natural and must NOT repeat or closely
  copy any of these recent lines: {recent}
- "hook": a curiosity-sparking Arabic opening line, max 6 words, not a copy of sentence 1.
- "thumb": the thumbnail title as a list of exactly 2 very short Arabic lines (each 1-3 words, 5 words max in total):
  line 1 names the subject, line 2 is the shocking / curious twist (e.g. ["قواقع الحوت", "سر لا يُفهم"]). Bold, clickable,
  no punctuation except ? or !, no emoji.
- "title": Arabic, max 60 characters, no emoji. "description": two short Arabic sentences.
- "hashtags": 5 short words (Arabic or English) without '#', use _ instead of spaces.
Return ONLY JSON: {{"sentences": ["..."], "cta": "...", "hook": "...", "thumb": ["...", "..."], "title": "...", "description": "...", "hashtags": ["..."]}}

For reference only - what the original said and roughly when (do NOT translate it word by word):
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
                  {"model": model, "max_tokens": 7000, "temperature": temperature, "system": SYSTEM,
                   "messages": [{"role": "user", "content": prompt}]})
        r.raise_for_status()
        text = r.json()["content"][0]["text"]
    elif os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"):
        url = os.environ["LLM_BASE_URL"].rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + os.environ["LLM_API_KEY"]}
        body = {"model": model, "temperature": temperature, "max_tokens": 7000,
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


def check(data, lo, hi, recent, soft):
    """Reason to reject the written script, or None when it is good. The length window is strict on the first try and
    a bit wider afterwards (the dubber can still stretch the voice by a few percent)."""
    if not isinstance(data, dict):
        return "answer must be a JSON object"
    sents = data.get("sentences")
    if not isinstance(sents, list) or len(sents) < 3:
        return "\"sentences\" must be a list of at least 3 spoken sentences"
    for i, x in enumerate(sents):
        x = str(x).strip()
        if not AR.search(x):
            return f"sentence {i} has no Arabic text"
        if FOREIGN.search(x):
            return f"sentence {i} contains English/{LANG_NAME} letters - write Arabic script only"
    soft["n"] += 1
    f_lo, f_hi = (1.0, 1.0) if soft["n"] == 1 else (0.88, 1.15)
    total = sum(len(str(x).strip()) for x in sents)
    if total < lo * f_lo:
        return (f"the narration has only {total} characters but it must have between {lo} and {hi}: it is too short and "
                f"would leave the video silent. Expand it (more vivid explanation, suspense, a recap) without inventing facts")
    if total > hi * f_hi:
        return f"the narration has {total} characters but it must have between {lo} and {hi}: shorten it"
    cta = str(data.get("cta") or "").strip()
    if not AR.search(cta) or FOREIGN.search(cta) or not SUBSCRIBE.search(cta) or not 15 <= len(cta) <= 200:
        return "\"cta\" must be one Arabic sentence of 8-18 words that asks to like and subscribe (contains اشترك)"
    if cta in recent:
        return "\"cta\" repeats a recent line - write a new one"
    return None


def fallback(segs, title, recent):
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
    lines, t = [x for x in out[:len(segs)] if x], (out[len(segs)] if title else "")
    return {"sentences": lines, "cta": pick_cta(recent), "hook": random.choice(HOOKS), "title": (t or lines[0])[:60],
            "description": " ".join(lines[:2])[:300], "hashtags": ["حقائق", "معلومات", "هل_تعلم"]}


def pick_cta(recent):
    fresh = [c for c in CTAS if c not in recent] or CTAS
    return random.choice(fresh)


def localize(segs, title, duration, recent_cta=(), cps=None):
    """-> {"sentences": [...], "cta", "hook", "title", "description", "hashtags", "facts"}
    The narration is written to fill the whole `duration` (seconds) of the video."""
    recent = list(recent_cta)[-6:]
    window = max(4.0, duration - 0.5)
    target = int(max(2.0, window - 1.2) * (cps or CPS))     # cps = measured speed of the chosen voice (see dub.calibrate)
    lo, hi = int(target * 0.88), int(target * 1.12)
    items = [{"at": round(s["start"]), "said": s["text"]} for s in segs]
    brief = understand(segs, title) if (os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")) else {}
    prompt = WRITE_PROMPT.format(
        seconds=int(round(duration)), lang=LANG_NAME, topic=brief.get("topic") or title,
        facts=json.dumps(brief["facts"], ensure_ascii=False) if brief.get("facts")
        else f'(not prepared - work out the facts yourself from the "said" texts and the title: {title})',
        names=json.dumps(brief.get("names") or {}, ensure_ascii=False), min_chars=lo, max_chars=hi, target_chars=target,
        cta_style=random.choice(CTA_STYLES), recent=json.dumps(recent, ensure_ascii=False) if recent else "(none)"
    ) + json.dumps(items, ensure_ascii=False)
    soft = {"n": 0}
    data = ask(prompt, validate=lambda d: check(d, lo, hi, recent, soft), temperature=0.8)
    if data is None:
        log.warning("no usable script from the LLM - falling back to a literal Google Translate")
        data = fallback(segs, title, recent)
    data["sentences"] = [str(x).strip() for x in data["sentences"] if str(x).strip()]
    data["cta"] = str(data.get("cta") or "").strip() or pick_cta(recent)
    hook = str(data.get("hook") or "").strip().strip("\"'«»")
    data["hook"] = (hook if AR.search(hook) and not FOREIGN.search(hook) else random.choice(HOOKS))[:70]
    thumb = [str(x).strip().strip("\"'«»") for x in (data.get("thumb") or []) if str(x).strip()][:2]
    if len(thumb) < 2 or any(FOREIGN.search(x) or not AR.search(x) for x in thumb) or sum(len(x.split()) for x in thumb) > 7:
        words = data["hook"].replace("!", "").replace("؟", "").split()          # no good thumbnail title: split the hook
        half = max(1, (len(words) + 1) // 2)
        thumb = [" ".join(words[:half]), " ".join(words[half:])] if len(words) > 1 else [data["hook"], ""]
    data["thumb"] = thumb
    data["title"] = str(data.get("title") or data["hook"]).strip()[:65]
    data["description"] = str(data.get("description") or "").strip()
    data["hashtags"] = [str(h).strip("# ") for h in data.get("hashtags") or []][:6]
    data["facts"] = brief.get("facts") or []
    log.info("script: %d sentences, %d characters (target %d for %.0f s)", len(data["sentences"]),
             sum(len(x) for x in data["sentences"]), target, duration)
    return data
