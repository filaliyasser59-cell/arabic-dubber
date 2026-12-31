"""Orchestrator: friend's video -> speech -> NEW Arabic script -> Arabic voice -> captions -> YouTube."""
import argparse
import base64
import os
import shutil
from datetime import datetime, timezone

import dub
import fetch
import safety
import render
import transcribe
import translate
import upload
from utils import COOKIES, HISTORY, OUT, WORK, log, now_iso, read_json, set_output, write_json

END_TEXT = os.getenv("END_TEXT", "تابعنا لمزيد من الحقائق")
ENERGY = float(os.getenv("VOICE_ENERGY", "1.12"))   # >1: the script is written for a slightly faster, more energetic delivery
BADGE = os.getenv("BADGE_TEXT", "")          # optional badge, e.g. "حقيقة رقم {n}" (off by default)


def prepare_cookies():
    raw = os.getenv("YT_COOKIES", "").strip()
    if not raw:
        log.warning("YT_COOKIES is empty - YouTube may block the download")
        return
    if "\t" not in raw and "Netscape" not in raw[:60]:  # also accept a base64 copy of the file
        try:
            raw = base64.b64decode(raw).decode("utf-8")
        except Exception:  # noqa: BLE001
            pass
    COOKIES.write_text(raw.replace("\r\n", "\n") + "\n", encoding="utf-8")
    os.chmod(COOKIES, 0o600)


def wipe_cookies():
    if COOKIES.exists():
        try:
            COOKIES.write_bytes(b"\0" * COOKIES.stat().st_size)
        finally:
            COOKIES.unlink(missing_ok=True)


def load_history():
    h = read_json(HISTORY, {}) or {}
    for k, v in (("processed", {}), ("channel_last_used", {}), ("failed", {}), ("counter", 0), ("recent_cta", []), ("cps", {})):
        h.setdefault(k, v)
    return h


def process(ch, v, hist, filter_content=False):
    """Download -> transcribe -> write script -> dub -> render. Returns (render result, metadata)."""
    dv = fetch.download(v)
    verdict, why, scene = safety.check(dv["path"], WORK)
    if verdict is False and filter_content:
        raise safety.Rejected(why)
    if verdict is None and filter_content and os.getenv("MODESTY_STRICT") == "1":
        raise safety.Rejected("could not be checked (strict mode): " + why)
    if verdict is False:
        log.warning("modesty filter would reject this video (%s) - kept because it was chosen by hand", why)
    segs, eng = transcribe.transcribe(dv["path"], WORK, dv["title"])
    cps = dub.calibrate(hist["cps"], WORK)          # how fast the chosen voice speaks -> script of the right length
    tr = translate.localize(segs, dv["title"], dv["duration"], hist.get("recent_cta", []), (cps * ENERGY if cps else None), eng, scene)
    voice = dub.build_voice(tr["sentences"], tr["cta"], dv["duration"], WORK / "voice.wav", WORK)
    key = dub.voice_key(voice["provider"])
    old = hist["cps"].get(key)
    hist["cps"][key] = round(voice["cps"] if not old else 0.5 * old + 0.5 * voice["cps"], 2)    # keep learning
    job = {"video": dv["path"], "voice": str(WORK / "voice.wav"), "timeline": voice["timeline"], "cta": voice["cta"],
           "body_end": voice["body_end"], "end_len": voice["end_len"], "video_stretch": voice["video_stretch"],
           "hook": tr["hook"], "thumb": tr["thumb"], "badge": BADGE.format(n=hist["counter"] + 1) if BADGE else "",
           "cover": ch.get("cover"), "logo_pos": ch.get("logo_pos"), "stamp": ch.get("stamp"),
           "brand": os.getenv("BRAND", "")}
    res = render.build(job, OUT)
    meta = upload.build_metadata(tr, END_TEXT)
    write_json(OUT / "metadata.json", {**meta, "source": v["url"], "cta": tr["cta"], "facts": tr.get("facts", []), "extras": tr.get("extras", [])})
    write_json(OUT / "transcript.json", {"original": [s["text"] for s in segs], "arabic": tr["sentences"], "cta": tr["cta"]})
    hist["recent_cta"] = (hist.get("recent_cta", []) + [tr["cta"]])[-8:]
    return res, meta


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--channel", default="", help="channel name from channels.json")
    p.add_argument("--video", default="", help="process this YouTube URL instead of picking one")
    p.add_argument("--no-upload", action="store_true")
    a = p.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    uploaded = None
    try:
        prepare_cookies()
        hist = load_history()
        # The workflow is scheduled several times in the evening as a safety net (GitHub sometimes delays or skips a scheduled
        # run). Only ONE scheduled run per day does the work: the later ones find today's mark and stop at once.
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        scheduled = (os.getenv("GITHUB_EVENT_NAME") == "schedule" or os.getenv("AUTO_RUN") == "true") and not a.video
        if scheduled and hist.get("last_scheduled_day") == today:
            log.info("scheduled run: today's video (%s) was already made - nothing to do", today)
            return
        res = meta = v = ch = None
        picks = 1 if a.video else int(os.getenv("MAX_PICKS", "8"))        # a rejected video is skipped, the next one is tried
        for attempt in range(picks):
            if a.video:
                v = fetch.video_info(a.video)
                ch = next((c for c in fetch.load_channels() if c["name"].lower() == a.channel.lower()),
                          {"name": a.channel or "Original channel"})
            else:
                try:
                    ch, v = fetch.pick_video(hist, a.channel)
                except fetch.NoNewVideo:
                    msg = ("Nothing to do: every recent video of the channel was already processed (or failed twice). "
                           "Wait for a new video, run with a video link, or clean history.json (see README).")
                    log.info(msg)
                    if os.getenv("GITHUB_STEP_SUMMARY"):
                        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
                            fh.write("### " + msg + "\n")
                    return
            try:
                res, meta = process(ch, v, hist, filter_content=not a.video)
                break
            except safety.Rejected as e:
                log.warning("skipping %s (%s): %s", v["id"], v["title"][:60], e)
                hist["processed"][v["id"]] = {"channel": ch["name"], "date": now_iso(), "title": v["title"],
                                              "youtube": None, "skipped": str(e)[:200]}
                write_json(HISTORY, hist)
            except Exception as e:
                text = str(e).lower()
                temporary = any(k in text for k in ("not a bot", "sign in to confirm", "429", "timed out", "timeout", "temporar",
                                                    "connection", "unable to download", "quota", "rate limit", "http error 5"))
                if temporary:        # YouTube / network / quota hiccup: the video is fine, the next trigger tries it again
                    log.warning("temporary problem - the video is NOT marked as failed: %s", str(e)[:200])
                else:
                    hist["failed"][v["id"]] = hist["failed"].get(v["id"], 0) + 1
                    write_json(HISTORY, hist)
                raise
        if res is None:
            log.info("no suitable video found after %d tries", picks)
            return
        if not a.no_upload:
            try:
                uploaded = upload.upload_video(res["video"], meta, res["thumb"])
                log.info("uploaded: %s", uploaded["url"])
            except Exception as e:  # noqa: BLE001
                # Do NOT mark the video / the day as done: the run fails (red) and the next trigger of the day retries.
                # The finished video is kept as an Artifact meanwhile.
                log.error("UPLOAD FAILED - not marked as done, will be retried: %s", str(e)[:300])
                raise
        now = now_iso()
        hist["processed"][v["id"]] = {"channel": ch["name"], "date": now, "title": v["title"],
                                      "youtube": (uploaded or {}).get("url")}
        hist["channel_last_used"][ch["name"]] = now
        hist["counter"] += 1
        if scheduled:
            hist["last_scheduled_day"] = today
        write_json(HISTORY, hist)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as f:
                f.write(f"### {meta['title']}\n- source: {v['url']} ({ch['name']})\n"
                        f"- {uploaded['url'] if uploaded else 'not uploaded - see the Artifact'}\n")
    finally:
        set_output("uploaded", "true" if uploaded else "false")
        wipe_cookies()
        shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    main()
