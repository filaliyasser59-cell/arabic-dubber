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
CTAS = [      # SHORT closing lines spoken over the end card (one is chosen each time, none repeats until all were used)
    "لا تنسَ متابعة القناة!",
    "تابعنا ليصلك كل جديد!",
    "اشترك في القناة ولا تفوّت الجديد.",
    "اضغط اشتراك ليصلك المزيد!",
    "المزيد في انتظارك، فتابع القناة!",
    "لا يفوتك جديدنا، اشترك الآن!",
    "اشترك الآن وفعّل الجرس!",
    "قناتنا مليئة بالمفاجآت، فاشترك!",
    "تابعنا، فغداً حقيقة جديدة!",
    "انضم إلينا واشترك في القناة!",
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

SYSTEM = ("You are a senior Arabic editor and scriptwriter for short videos. Accuracy comes first: you never change the "
          "meaning of what the original speaker said and you never write a word you are not sure exists in Arabic. "
          "You answer with one valid JSON object and nothing else.")

UNDERSTAND_PROMPT = """Prepare the content of a short video for an Arabic scriptwriter.
You get the title, the speech-to-text transcript ({lang}) cut into numbered beats, and an English translation of the same
speech made by a second speech model. Both come from automatic recognition and contain mistakes: compare them with each
other, with the title and with common sense, and work out what the speaker REALLY said.
Return ONLY JSON:
{{"topic": "what the video is about, one English sentence",
 "facts": ["EVERY statement of the speaker, one per item, as a clear English sentence, in the order told. Keep all
   details: numbers, names, places, causes, steps, comparisons, warnings. Do not add anything the speaker did not say
   and do not drop anything. Skip only pure filler such as 'follow for more'."],
 "names": {{"name or technical term as the speaker says it": "the usual Arabic word or spelling"}},
 "unsure": ["parts that remain unclear (may be empty)"]}}
TITLE: {title}
ENGLISH TRANSLATION BY THE SECOND MODEL: {english}
BEATS:
"""

WRITE_PROMPT = """Write the Arabic voice-over for a short vertical video that lasts {seconds} seconds.
Your job is to RE-TELL, in excellent simple Arabic, what the original speaker said - the same meaning, the same details, the
same order - and to ENRICH it with the verified extra facts below. A friend of the speaker will compare your script with the
original, so every item of the video must be there.

WHAT THE SPEAKER SAID (keep every item, in this order): {facts}
VERIFIED EXTRA FACTS (true, from research - weave them in naturally right after the item they belong to): {extras}
Topic: {topic}
Arabic words for names / terms: {names}
WHAT THE FRAMES SHOW (trust it for the names of animals / objects / places): {scene}
STORY PLAN (follow its order and its closing idea): {plan}

FAITHFULNESS - the most important rules
- Every sentence must come from the items above or from the VERIFIED EXTRA FACTS. Never add any other facts, numbers, names,
  places, examples or claims. Never drop an item of the video and never change what it means.
- ARAB AUDIENCE: the narrator is an Arab presenter talking about the world. Money is ALWAYS in US dollars ("نحو 500 دولار"),
  never rupees / yuan; no "our country / our India / here we"; a custom or place of another country is told in the third person
  ("في الهند ...") or made general ("في بعض الدول ..."). Names of animals / objects must match what the frames show.
- LANGUAGE LEVEL - very simple Modern Standard Arabic (فصحى بسيطة): the everyday words that EVERY Arab, from Morocco to Iraq,
  understands at once, like a friendly presenter talking to a general audience. Not dialect (no عامية: never "شو، كتير، هيك،
  ليش، دلوقتي، مرة، حيل"...) but also not literary or bookish: no rare, old, poetic or "heavy" words, no unusual verb forms
  (for example no passive verbs such as يُجَنّ or يُعْنَى). When two words mean the same, ALWAYS take the shorter and more common
  one: بسبب (not جراء)، لكن (not بيد أن)، يحتاج (not يستلزم)، يظهر (not يتجلى)، يبدأ (not يشرع)، مدهش (not باهر)،
  كبير (not ضخم جدا when كبير is enough)، يقول (not يصرح)، يبحث عن (not يستقصي). Test every word: would a 12-year-old from
  any Arab country know it without thinking? If not, replace it or explain the idea in a few simple words.
  NEVER create an Arabic word that merely sounds or looks like a {lang} or English word. When a term has no common Arabic
  equivalent, explain its meaning in a few simple words instead.
- Write every word with correct spelling (for example الإنسان, never إنساء). Re-read each sentence before answering:
  a sentence a native speaker would find strange or unclear must be rewritten.
- A voice engine reads the script aloud. For EVERY word that can be read in more than one way, write the short vowel marks
  (tashkeel) on THAT word only, e.g. the animals "أُسُود" (not the colour أَسْوَد), "عِلْم" vs "عَلَم", "مَلِك" vs "مَلَك",
  "حُبّ" vs "حَبّ". Plural of أسد is أُسُود, singular is أَسَد. No tashkeel on words that are not ambiguous.

COMPLETENESS - it must read like a polished mini-documentary, never like something cut:
- a gripping opening, a clear development in which each sentence leads naturally to the next (use links such as لكن، لذلك،
  والأغرب، والسبب؟), and a strong closing sentence that answers the question the opening raised.
- no item left half told, no sudden jump, no sentence that ends abruptly or depends on something that was dropped.

LENGTH: the narration is spoken from the first second to the last one. Write between {min_chars} and {max_chars} Arabic
characters in total (spaces included), aim for about {target_chars}. To fill the time use, in this order: the verified extra
facts, explaining an item again in simpler words, linking items with their cause and effect (only when the facts say so), short
rhetorical questions, and a final recap. When the text is too long, make sentences tighter but keep every item of the video.

STYLE: a lively, enthusiastic presenter who is genuinely excited to share this, speaking briskly. Short spoken sentences (max 14
words), exclamations at the surprising moments, questions to keep the viewer curious, varied sentence openings. Never stiff,
never word-by-word. Arabic letters only: no Latin / {lang} letters. Numbers below eleven as words. Use , . ? ! so the captions
break well. Do not mention the original video, the channel, research or translation. NO like / subscribe request anywhere.

FIELDS
- "sentences": the spoken sentences, in order (usually 8-30).
- "hook": a curiosity-sparking Arabic opening line, max 6 words, that names the REAL subject of this video (for example
  "الأسود تفعل هذا لسبب غريب!"). Never a generic phrase such as "معلومة لن تصدقها". Not a copy of sentence 1.
- "thumb": the thumbnail title as a list of exactly 2 very short Arabic lines (1-3 words each, 5 words max in total).
  It must be understood in ONE second by someone who has not seen the video: line 1 names the subject, line 2 says the
  surprising thing or asks the question about it, in plain everyday words. Never vague or poetic words (سر، لغز، غامض،
  مجمد...) unless the video is literally about that. Good: ["النمر يأكل مثلجات؟", "لكن ما الغريب؟"], ["الأسود تزأر", "لهذا السبب!"].
  Bad: ["مصاصة النمر", "سر مجمد"] (nobody understands it). Specific to THIS video, true to it.
- "title": Arabic, max 60 characters, no emoji. "description": two short Arabic sentences.
- "hashtags": 5 short words (Arabic or English) without '#', use _ instead of spaces.
Return ONLY JSON: {{"sentences": ["..."], "hook": "...", "thumb": ["...", "..."], "title": "...", "description": "...", "hashtags": ["..."]}}
"""

PROOF_PROMPT = """You are a meticulous Arabic copy-editor with a native ear. Below are (1) what the original speaker said, in
English, and (2) the Arabic voice-over script written from it. Fix the script:
1. Correct every spelling, hamza, letter and grammar mistake, and any word that does not exist or is a strange guess at a
   foreign word (for example "إنساء" must be "إنسان").
2. Replace every rare, literary, heavy or unnatural word with a simple everyday one that all Arabs understand (simple Modern
   Standard Arabic - not dialect, not bookish); no unusual verb forms (no passives like يُجَنّ). Test: would a 12-year-old
   from any Arab country know it at once?
   Every word that can be read in two ways (أُسُود lions vs أَسْوَد black, عِلْم vs عَلَم, مَلِك vs مَلَك...) must carry the
   correct tashkeel on that word, because a voice engine reads this text aloud; do not add tashkeel anywhere else.
3. Any sentence that says something the speaker did not say, or changes what he said, must be rewritten to match the facts;
   if a fact is missing from the script, add it in the right place.
4. Keep the energetic tone, the order, the number of sentences (+-2) and the total length (+-10%).
{flags}Return ONLY JSON: {{"sentences": ["..."], "notes": "what you fixed, in a few words"}}
WHAT THE SPEAKER SAID: {facts}
SCRIPT: """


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


def _call(model, prompt, temperature, effort="medium"):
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
            extras["reasoning_effort"] = effort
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


def ask(prompt, validate=None, temperature=0.6, effort="medium"):
    """Validated JSON from the first model that gives a usable answer (2 tries per model, the second one with the
    reason for the rejection). None when nothing works or no key is set."""
    if not (os.getenv("ANTHROPIC_API_KEY") or (os.getenv("LLM_API_KEY") and os.getenv("LLM_BASE_URL"))):
        return None
    for model in _models():
        note = ""
        for _ in range(2):
            try:
                data = _call(model, prompt + note, temperature, effort)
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
def understand(segs, title, english=""):
    """Pass 1: {"topic", "facts", "names"} (empty dict when it fails - pass 2 then works from the raw transcript)."""
    items = [{"i": i, "text": s["text"]} for i, s in enumerate(segs)]
    data = ask(UNDERSTAND_PROMPT.format(lang=LANG_NAME, title=title, english=english or "(not available)")
               + json.dumps(items, ensure_ascii=False),
               validate=lambda d: None if isinstance(d.get("facts"), list) and d["facts"] else "no facts list",
               temperature=0.1, effort="medium")
    return data or {}


def spell_flags(sentences):
    """Words a real Arabic spell-checker (hunspell-ar, installed by the workflow) does not know: the proofreader decides
    which are real mistakes. [] when hunspell is not installed."""
    import subprocess
    text = "\n".join(re.sub(r"[\u064B-\u0652\u0640]", "", s) for s in sentences)
    try:
        out = subprocess.run(["hunspell", "-d", "ar", "-l"], input=text, capture_output=True, text=True, timeout=30).stdout
    except Exception:  # noqa: BLE001
        return []
    return sorted({w for w in out.split() if len(w) > 2})[:40]


def proofread(sentences, facts, total):
    """Pass 3: an independent Arabic editor pass (typos, odd words, faithfulness). Returns the better script."""
    flags = spell_flags(sentences)
    note = (f"A spell-checker flagged these words (some may be fine proper names): {json.dumps(flags, ensure_ascii=False)}\n"
            if flags else "")

    def valid(d):
        s = d.get("sentences")
        if not isinstance(s, list) or abs(len(s) - len(sentences)) > 3:
            return "wrong number of sentences"
        s = [str(x).strip() for x in s]
        if any(not AR.search(x) or FOREIGN.search(x) for x in s):
            return "every sentence must be Arabic only"
        n = sum(len(x) for x in s)
        return None if 0.85 * total <= n <= 1.15 * total else f"length changed too much ({n} vs {total} characters)"
    data = ask(PROOF_PROMPT.format(flags=note, facts=json.dumps(facts, ensure_ascii=False))
               + json.dumps(sentences, ensure_ascii=False), validate=valid, temperature=0.1, effort="medium")
    if not data:
        log.warning("proofreading pass failed - keeping the first version")
        return sentences
    log.info("proofread: %s", str(data.get("notes") or "")[:160])
    return [str(x).strip() for x in data["sentences"] if str(x).strip()]


TITLES_PROMPT = """You write the on-screen titles of a short video from its FINISHED Arabic script.
A viewer who sees only these texts must understand what the video shows. Use the concrete subject and the real thing that
happens in the script (the animal, the object, the action, the surprising fact). No vague, poetic or punning words such as
سر، لغز، غامض، مجمد as a joke - unless the video is really about a mystery.
- "hook": max 6 words, one clear sentence or question with the real subject, curious but truthful
  (good: "لماذا يخاف الأسد من هذا؟").
- "thumb": exactly 2 lines, each 1-3 words (max 6 in total). Line 1 = the concrete subject, line 2 = what happens or the
  surprise; read together they must form ONE understandable title.
  GOOD: ["النمر والمصاصة المجمدة", "هل يحبها حقاً؟"]   BAD: ["مصاصة النمر", "سر مجمد"]
- "title": max 60 characters, includes the subject word, no emoji. "description": two short Arabic sentences.
- "hashtags": 5 short words without '#', use _ instead of spaces.
Very simple everyday Arabic words every Arab understands (not dialect, not bookish), correct spelling, Arabic only; tashkeel only on a word that could be read in two ways.
Return ONLY JSON: {{"hook": "...", "thumb": ["...", "..."], "title": "...", "description": "...", "hashtags": ["..."]}}
WHAT THE VIDEO SAYS (English): {facts}
ARABIC SCRIPT: """


def _titles_ok(d):
    if not isinstance(d, dict):
        return "answer must be a JSON object"
    hook, th = str(d.get("hook") or "").strip(), d.get("thumb")
    if not AR.search(hook) or FOREIGN.search(hook) or len(hook.split()) > 8:
        return "\"hook\" must be Arabic, at most 6 words"
    if not isinstance(th, list) or len(th) != 2 or any(not AR.search(str(x)) or FOREIGN.search(str(x)) for x in th):
        return "\"thumb\" must be exactly 2 Arabic lines"
    if any(len(str(x).split()) > 4 for x in th) or sum(len(str(x).split()) for x in th) > 7:
        return "\"thumb\" lines are too long (1-3 words each)"
    if not AR.search(str(d.get("title") or "")):
        return "\"title\" must be Arabic"
    return None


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
                f"would leave the video silent. Lengthen it ONLY by explaining the same items again in simpler words, linking them, short questions and a recap - never by adding new facts")
    if total > hi * f_hi:
        return f"the narration has {total} characters but it must have between {lo} and {hi}: shorten it"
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


RESEARCH_PROMPT = """You are a careful fact researcher for a short video. Below is the title and what the video says (English).
Search the web and find RELIABLE extra information about its subject that makes a richer, more interesting voice-over: what the
thing is, who / where, why it happens, how it works, one surprising related fact, a useful comparison.
If the clip is just funny, a prank or an experiment with little real-world information, give background about its SUBJECT
instead (the animal, the object, the place, the science behind it).
Rules: only facts supported by what you found (or common knowledge you are 100% sure of). No guesses, no rumours; no exact
numbers or dates unless a source gives them. Do not repeat what the video already says.
Return ONLY JSON: {{"extras": ["one clear English sentence per item, 3 to 8 items"], "sources": ["site or url"]}}
TITLE: {title}
THE VIDEO SAYS: {facts}
"""

EXTRACT_PROMPT = """Below are the title of a short video, what it says (English) and text excerpts from encyclopedia pages.
Pick 3 to 6 TRUE, interesting facts about the video's subject that are stated in the excerpts and that the video does NOT already
say. Copy numbers exactly as written; never invent anything. If the excerpts are irrelevant return an empty list.
Return ONLY JSON: {{"extras": ["one clear English sentence per item"]}}
TITLE: {title}
THE VIDEO SAYS: {facts}
EXCERPTS: {snippets}
"""

KNOWLEDGE_PROMPT = """Give 3 to 5 facts about the subject of this short video that you are 100% CERTAIN are true and widely known
(what it is, why it happens, a well-known related fact). No exact numbers or dates unless you are completely sure. Do not repeat what
the video says. If you are not sure of anything return an empty list.
Return ONLY JSON: {{"extras": ["one clear English sentence per item"]}}
TITLE: {title}
THE VIDEO SAYS: {facts}
"""


def _json_in(text):
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON in the answer")
    return json.loads(m.group(0))


def _clean_extras(data):
    items = data.get("extras") if isinstance(data, dict) else None
    out = []
    for x in items or []:
        x = str(x).strip()
        if 15 <= len(x) <= 400 and x not in out:
            out.append(x)
    return out[:8]


def _gemini_search(prompt):
    """One question to Gemini with Google Search switched on. Returns (text, [source urls]) or (None, [])."""
    from dub import gemini_key
    key = gemini_key()
    if not key:
        return None, []
    models = [m.strip() for m in (os.getenv("RESEARCH_MODELS") or os.getenv("LLM_MODEL") or "").split(",") if m.strip().startswith("gemini")]
    models = models or ["gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-2.5-flash"]
    for model in models:
        try:
            r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                              headers={"x-goog-api-key": key}, timeout=120,
                              json={"contents": [{"role": "user", "parts": [{"text": prompt}]}],
                                    "tools": [{"google_search": {}}], "generationConfig": {"temperature": 0.2}})
            if r.status_code != 200:
                log.warning("research with %s: HTTP %s", model, r.status_code)
                continue
            cand = (r.json().get("candidates") or [{}])[0]
            text = "".join(p.get("text", "") for p in (cand.get("content") or {}).get("parts", []))
            chunks = (cand.get("groundingMetadata") or {}).get("groundingChunks") or []
            return text, [c["web"]["uri"] for c in chunks if c.get("web", {}).get("uri")][:5]
        except Exception as e:  # noqa: BLE001
            log.warning("research with %s failed: %s", model, str(e)[:120])
    return None, []


def _wikipedia(query, limit=2):
    """Intro texts of the best matching Wikipedia pages (English, then Arabic). Free, no key."""
    out = []
    for lang in ("en", "ar"):
        try:
            base = f"https://{lang}.wikipedia.org/w/api.php"
            hits = requests.get(base, timeout=20, params={"action": "query", "list": "search", "srsearch": query, "format": "json",
                                                          "srlimit": limit}).json()["query"]["search"]
            for h in hits:
                page = requests.get(base, timeout=20, params={"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1,
                                                              "titles": h["title"], "format": "json"}).json()["query"]["pages"]
                txt = next(iter(page.values())).get("extract", "")
                if len(txt) > 200:
                    out.append(f"[{lang}.wikipedia: {h['title']}] {txt[:1500]}")
        except Exception as e:  # noqa: BLE001
            log.warning("wikipedia (%s) failed: %s", lang, str(e)[:100])
    return out[:3]


def research(topic, title, facts):
    """Verified extra facts about the video's subject (English sentences), so the narration is richer than a plain retelling.
    1) Gemini + Google Search  2) Wikipedia excerpts read by the LLM  3) the LLM's own certain knowledge. [] when nothing is found."""
    if os.getenv("RESEARCH", "1") == "0" or not facts:
        return []
    facts_json = json.dumps(facts, ensure_ascii=False)
    extras, how = [], ""
    try:
        text, srcs = _gemini_search(RESEARCH_PROMPT.format(title=title, facts=facts_json))
        if text:
            extras = _clean_extras(_json_in(text))
            how = "Google Search" + (f" ({', '.join(srcs[:2])})" if srcs else "")
    except Exception as e:  # noqa: BLE001
        log.warning("search research unusable: %s", str(e)[:120])
    if not extras:
        snippets = _wikipedia(topic or title)
        if snippets:
            d = ask(EXTRACT_PROMPT.format(title=title, facts=facts_json, snippets=json.dumps(snippets, ensure_ascii=False)),
                    validate=lambda d: None if isinstance(d.get("extras"), list) else "no extras list", temperature=0.1, effort="low")
            extras, how = _clean_extras(d or {}), "Wikipedia"
    if not extras:
        d = ask(KNOWLEDGE_PROMPT.format(title=title, facts=facts_json),
                validate=lambda d: None if isinstance(d.get("extras"), list) else "no extras list", temperature=0.1, effort="low")
        extras, how = _clean_extras(d or {})[:4], "model knowledge"
    log.info("research: %d extra facts via %s", len(extras), how or "nothing found")
    return extras



FX_NOTE = ("1 US dollar is about {inr} Indian rupees, 7.2 Chinese yuan (RMB), 0.93 euro, 0.78 pound, 150 yen, 3.7 dirham, 3.75 riyal; "
           "1 lakh = 100,000 and 1 crore = 10,000,000")

LOCALIZE_PROMPT = """You adapt the facts of a short video for an ARAB audience. The speaker is probably Indian (or Chinese...), the
viewers are Arabs. Rewrite the facts below (same order; keep EVERY fact; you may split or merge items) applying these rules:
1. MONEY: every amount of money becomes US dollars, rounded, written "about $X". Rates: {fx}. Convert lakh / crore first.
   Unknown currency: keep the amount and name the currency in plain words.
2. NATIONAL VOICE: when the speaker says "our country / our India / here in India / we", rewrite it as the outside narrator would:
   third person ("in India ...") when the topic is India itself or something located in it (a monument, a city, a custom);
   general ("in many countries", "people in some places") when it is only a local remark that would confuse Arab viewers.
   Never keep "we / our" meaning the speaker's nation.
3. LOCAL REFERENCES (brands, festivals, celebrities, TV shows, local foods or units): keep only if essential and add a short plain
   explanation, otherwise make it general. Convert miles, Fahrenheit, pounds, feet to km, Celsius, kg, metres (approximately).
4. SCENE CHECK: below is what the video frames show. If a fact names an animal, object or place that clearly CONTRADICTS the frames
   (for example "tiger" while the frames show a lion), correct the name to match the frames and list the correction in "conflicts".
   If you are not sure, keep the fact unchanged.
Return ONLY JSON: {{"facts": ["..."], "conflicts": ["what was corrected"]}}
SCENE: {scene}
FACTS: """

PLAN_PROMPT = """You are the story editor of a viral educational short video of {seconds} seconds for Arab viewers.
From the facts of the video and the verified extra facts, plan the narration: the angle that hooks the viewer (a question or a
surprise), the order of the beats, where each extra fact goes, and how it ends. EVERY fact of the video must be used, the story must
flow logically with no jump of topic, and the viewer must learn something useful.
Return ONLY JSON: {{"angle": "...", "beats": [{{"role": "hook|setup|detail|twist|extra|conclusion", "text": "what this beat says, one English line"}}], "closing": "what the last sentence leaves the viewer with"}}
TITLE: {title}
FACTS OF THE VIDEO: {facts}
VERIFIED EXTRA FACTS: {extras}
"""

CRITIC_PROMPT = """You are the strictest editor of a viral educational channel for Arab viewers. Judge this Arabic voice-over script
and FIX it.

SOURCE FACTS OF THE VIDEO (all must be present, none changed): {facts}
VERIFIED EXTRA FACTS (may be used): {extras}
WHAT THE FRAMES SHOW (trust it for names of animals / objects / places): {scene}
STORY PLAN: {plan}

Score each criterion 0-10, honestly and harshly:
- faithful: every source fact is present and means the same; nothing invented beyond the facts and extras
- complete: no sentence cut off, no half-told item, nothing depends on something missing, a satisfying ending
- flow: one logical story, each sentence leads to the next, NO sudden change of topic, no repeated sentence
- clear: simple everyday Modern Standard Arabic every Arab understands at once (no dialect, no bookish / rare words, no tangled long sentence)
- accuracy: names of animals / objects / places match the frames and facts (a lion is not a tiger); numbers are right
- local: money in US dollars, no "our India / here in India we", no lakh / crore, no unexplained local references
- value: the viewer learns something useful or surprising; no empty filler or silly sentence
- energy: a lively, enthusiastic presenter
Mark a problem as "must" when it is: a missing fact, a cut or unfinished sentence, a topic jump, a wrong name or number, dialect, India-only
wording, a nonsense / filler sentence, or a spelling mistake.
Then return the FULL corrected script in "sentences": fix every problem, keep the order and the total length within 10%, Arabic letters
only, tashkeel only on ambiguous words, max 14 words per sentence, NO like / subscribe request. If the script is already excellent
(overall >= 9 and no "must" problem) return it unchanged.
Return ONLY JSON: {{"scores": {{"faithful": 0, "complete": 0, "flow": 0, "clear": 0, "accuracy": 0, "local": 0, "value": 0, "energy": 0}}, "overall": 0, "problems": [{{"i": 0, "issue": "...", "must": true}}], "sentences": ["..."]}}
SCRIPT (a list, numbered from 0): """


def localize_facts(facts, scene):
    """Layer: money -> dollars, 'our India' -> neutral narrator, local references explained, names checked against the frames."""
    fx = FX_NOTE.format(inr=os.getenv("INR_PER_USD", "90"))

    def ok(d):
        f = d.get("facts")
        if not isinstance(f, list) or not f or not (0.6 * len(facts) <= len(f) <= 1.6 * len(facts) + 1):
            return "\"facts\" must keep every fact"
        return None
    d = ask(LOCALIZE_PROMPT.format(fx=fx, scene=json.dumps(scene, ensure_ascii=False) if scene else "(not available)")
            + json.dumps(facts, ensure_ascii=False), validate=ok, temperature=0.1, effort="medium")
    if not d:
        return facts, []
    out = [str(x).strip() for x in d["facts"] if str(x).strip()]
    if d.get("conflicts"):
        log.warning("names corrected against the frames: %s", str(d["conflicts"])[:300])
    return out or facts, [str(c) for c in d.get("conflicts") or []]


def plan_story(facts, extras, seconds, title):
    """Layer: the order of the beats, the hook angle, the closing idea (so the script flows and nothing is lost)."""
    d = ask(PLAN_PROMPT.format(seconds=int(seconds), title=title, facts=json.dumps(facts, ensure_ascii=False),
                               extras=json.dumps(extras, ensure_ascii=False)),
            validate=lambda d: None if isinstance(d.get("beats"), list) and d["beats"] else "no beats", temperature=0.3, effort="medium")
    return d or None


def _script_ok(sents, total):
    if not isinstance(sents, list) or len(sents) < 3:
        return "too few sentences"
    s = [str(x).strip() for x in sents]
    if any(not AR.search(x) or FOREIGN.search(x) for x in s):
        return "every sentence must be Arabic only"
    n = sum(len(x) for x in s)
    return None if 0.85 * total <= n <= 1.15 * total else f"length changed too much ({n} vs {total} characters)"


def critique_loop(sents, facts, extras, scene, plan, rounds=3):
    """Layer: a strict editor scores the script on 8 criteria and rewrites it; repeated (max 3 rounds) until the score is high and no
    'must' problem is left. Keeps the best valid version."""
    best = sents
    for r in range(rounds):
        total = sum(len(x) for x in best)
        d = ask(CRITIC_PROMPT.format(facts=json.dumps(facts, ensure_ascii=False), extras=json.dumps(extras, ensure_ascii=False),
                                     scene=json.dumps(scene, ensure_ascii=False) if scene else "(not available)",
                                     plan=json.dumps(plan, ensure_ascii=False) if plan else "(none)")
                + json.dumps(best, ensure_ascii=False),
                validate=lambda d, total=total: _script_ok(d.get("sentences"), total), temperature=0.2, effort="medium")
        if not d:
            log.warning("critic round %d: no usable answer - keeping the current script", r + 1)
            break
        try:
            overall = float(d.get("overall") or 0)
        except (TypeError, ValueError):
            overall = 0.0
        musts = [p for p in (d.get("problems") or []) if isinstance(p, dict) and p.get("must")]
        log.info("critic round %d: overall %.1f | scores %s | %d must-fix: %s", r + 1, overall, d.get("scores"), len(musts),
                 "; ".join(str(p.get("issue"))[:60] for p in musts[:4]))
        best = [str(x).strip() for x in d["sentences"] if str(x).strip()]
        if overall >= 8.5 and not musts:
            break
    return best



def pick_cta(recent):
    fresh = [c for c in CTAS if c not in recent] or CTAS
    return random.choice(fresh)


def localize(segs, title, duration, recent_cta=(), cps=None, english="", scene=None):
    """-> {"sentences": [...], "cta", "hook", "thumb", "title", "description", "hashtags", "facts"}
    1) understand what the speaker really said (Hindi + Whisper's English)  2) re-tell it faithfully in Arabic with the
    length of the video  3) independent proofreading (typos, odd words, faithfulness)."""
    recent = list(recent_cta)[-6:]
    window = max(4.0, duration - 0.5)
    target = int(max(2.0, window - 1.2) * (cps or CPS))     # cps = measured speed of the chosen voice (see dub.calibrate)
    keyed = bool(os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY"))
    brief = understand(segs, title, english) if keyed else {}
    facts = brief.get("facts") or []
    conflicts = []
    if facts and keyed and os.getenv("LAYERS", "1") != "0":
        facts, conflicts = localize_facts(facts, scene)                       # layer: dollars, neutral narrator, names vs frames
    extras = research(brief.get("topic") or title, title, facts) if facts else []
    plan = plan_story(facts, extras, duration, title) if facts and os.getenv("LAYERS", "1") != "0" else None     # layer: story plan
    faithful = sum(len(str(f)) for f in facts) + sum(len(e) for e in extras)     # what a faithful, enriched telling needs
    lo = int(min(0.88 * target, 2.0 * faithful)) if faithful else int(0.88 * target)
    lo = max(lo, 80)
    hi = max(int(1.12 * target), int(lo * 1.15))
    items = [{"at": round(s["start"]), "said": s["text"]} for s in segs]
    prompt = WRITE_PROMPT.format(
        seconds=int(round(duration)), lang=LANG_NAME, topic=brief.get("topic") or title,
        facts=json.dumps(facts, ensure_ascii=False) if facts
        else f'(not prepared - work out what was said from the transcript below and the title: {title}; English: {english})',
        names=json.dumps(brief.get("names") or {}, ensure_ascii=False), min_chars=lo, max_chars=hi,
        target_chars=max(lo, min(target, hi)),
        extras=json.dumps(extras, ensure_ascii=False) if extras else "(none found - use only the items of the video)",
        scene=json.dumps(scene, ensure_ascii=False) if scene else "(not available)",
        plan=json.dumps(plan, ensure_ascii=False) if plan else "(none - plan it yourself: hook, logical development, closing)") + \
        ("" if facts else "\nTRANSCRIPT: " + json.dumps(items, ensure_ascii=False))
    soft = {"n": 0}
    data = ask(prompt, validate=lambda d: check(d, lo, hi, recent, soft), temperature=0.3, effort="medium")
    if data is None:
        log.warning("no usable script from the LLM - falling back to a literal Google Translate")
        data = fallback(segs, title, recent)
    else:
        sents = [str(x).strip() for x in data["sentences"] if str(x).strip()]
        if facts and os.getenv("LAYERS", "1") != "0":
            sents = critique_loop(sents, facts, extras, scene, plan)             # layers: critic scores + rewrites until excellent
        data["sentences"] = proofread(sents, (facts or [english or title]) + extras, sum(len(x) for x in sents))
    data["sentences"] = [str(x).strip() for x in data["sentences"] if str(x).strip()]
    if keyed and facts:                                  # dedicated pass: clear hook / thumbnail title / title from the FINAL script
        tt = ask(TITLES_PROMPT.format(facts=json.dumps(facts, ensure_ascii=False)) + json.dumps(data["sentences"], ensure_ascii=False),
                 validate=_titles_ok, temperature=0.4, effort="medium")
        if tt:
            for k in ("hook", "thumb", "title", "description", "hashtags"):
                if tt.get(k):
                    data[k] = tt[k]
    data["cta"] = pick_cta(recent)                       # short, varied closing line (not written by the LLM)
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
    data["facts"] = facts
    data["extras"] = extras
    data["conflicts"] = conflicts
    log.info("script: %d sentences, %d characters (target %d for %.0f s)", len(data["sentences"]),
             sum(len(x) for x in data["sentences"]), target, duration)
    return data
