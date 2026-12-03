"""Orchestrator: friend's video -> speech -> NEW Arabic script -> Arabic voice -> captions -> YouTube."""
import argparse
import base64
import os
import shutil

import dub
import fetch
import render
import transcribe
import translate
import upload
from utils import COOKIES, HISTORY, OUT, WORK, log, now_iso, read_json, set_output, write_json

END_TEXT = os.getenv("END_TEXT", "تابعنا لمزيد من الحقائق")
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
    for k, v in (("processed", {}), ("channel_last_used", {}), ("failed", {}), ("counter", 0)):
        h.setdefault(k, v)
    return h

def process(ch, v, hist):
    """Download -> transcribe -> translate -> dub -> render. Returns (render result, metadata)."""
    dv = fetch.download(v)
    segs = transcribe.transcribe(dv["path"], WORK)
    tr = translate.localize(segs, dv["title"], bonus=os.getenv("EXTRA_FACT") == "1")
    lines, dsegs = list(tr["lines"]), list(segs)
    if tr["bonus"]:  # optional extra fact, spoken after the original content (review it before publishing!)
        t0 = segs[-1]["end"] + 0.4
        dsegs.append({"start": t0, "end": t0 + max(3.0, len(tr["bonus"]) / translate.CPS)})
        lines.append("معلومة إضافية: " + tr["bonus"])
    timeline, voice_end = dub.build_voice(dsegs, lines, WORK / "voice.wav", WORK)
    
    # هنا تم التعديل لاستخدام جملة النهاية العشوائية من translate.py
    job = {"video": dv["path"], "voice": str(WORK / "voice.wav"), "voice_end": voice_end, "timeline": timeline,
           "hook": tr["hook"], "badge": BADGE.format(n=hist["counter"] + 1) if BADGE else "", 
           "end_text": tr.get("end_text", END_TEXT), 
           "cover": ch.get("cover"), "logo_pos": ch.get("logo_pos"), "stamp": ch.get("stamp"),
           "brand": os.getenv("BRAND", "")}
           
    res = render.build(job, OUT)
    meta = upload.build_metadata(tr, END_TEXT)
    write_json(OUT / "metadata.json", {**meta, "source": v["url"], "bonus": tr["bonus"], "facts": tr.get("facts", [])})
    write_json(OUT / "transcript.json", [{"hindi": s["text"], "arabic": l} for s, l in zip(segs, tr["lines"])])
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
        if a.video:
            v = fetch.video_info(a.video)
            ch = next((c for c in fetch.load_channels() if c["name"].lower() == a.channel.lower()),
                      {"name": a.channel or "Original channel"})
        else:
            ch, v = fetch.pick_video(hist, a.channel)
        try:
            res, meta = process(ch, v, hist)
        except Exception:
            hist["failed"][v["id"]] = hist["failed"].get(v["id"], 0) + 1
            write_json(HISTORY, hist)
            raise
        if not a.no_upload:
            try:
                uploaded = upload.upload_video(res["video"], meta, res["thumb"])
                log.info("uploaded: %s", uploaded["url"])
            except Exception as e:  # noqa: BLE001
                log.error("upload failed - the video stays in output/ and is kept as an Artifact: %s", str(e)[:300])
        now = now_iso()
        hist["processed"][v["id"]] = {"channel": ch["name"], "date": now, "title": v["title"],
                                      "youtube": (uploaded or {}).get("url")}
        hist["channel_last_used"][ch["name"]] = now
        hist["counter"] += 1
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
