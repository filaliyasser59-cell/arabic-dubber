"""Orchestrator: friend's video -> Hindi speech -> Arabic text -> Arabic voice -> captions -> YouTube."""
import argparse
import base64
import os
import shutil
from pathlib import Path

import fetch
from utils import COOKIES, HISTORY, OUT, ROOT, WORK, gha_error, log, now_iso, read_json, set_output, write_json

END_TEXT = os.getenv("END_TEXT", "تابعنا لمزيد من الحقائق")
BADGE = os.getenv("BADGE_TEXT", "حقيقة رقم {n}")
FETCHED = ROOT / "fetched"                      # video handed from the download job to the dubbing job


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


def fetch_only(a):
    """Only download the next video (own job: if GitHub's IP is blocked, another server can try again)."""
    hist = load_history()
    if a.video:
        v, ch = fetch.video_info(a.video), {"name": a.channel or "manual"}
    else:
        ch, v = fetch.pick_video(hist, a.channel, inbox=False)
    dv = fetch.download(v)
    FETCHED.mkdir(exist_ok=True)
    shutil.copy(dv["path"], FETCHED / "video.mp4")
    write_json(FETCHED / "meta.json", {"channel": ch, "video": {k: v[k] for k in ("id", "title", "duration", "url")}})
    set_output("fetched", "true")
    log.info("fetched %s (%s)", v["id"], v["title"][:60])


def load_fetched(root):
    """(channel, video) from a folder made by fetch_only (searches sub-folders too), or None."""
    for meta in sorted(Path(root).rglob("meta.json")):
        data, video = read_json(meta), meta.parent / "video.mp4"
        if data and video.exists():
            return data["channel"], {**data["video"], "path": str(video)}
    return None


def process(ch, v, hist):
    """Download -> transcribe -> translate -> dub -> render. Returns (render result, metadata)."""
    import dub
    import render
    import transcribe
    import translate
    import upload
    dv = fetch.download(v)
    segs = transcribe.transcribe(dv["path"], WORK)
    tr = translate.localize(segs, dv["title"], bonus=os.getenv("EXTRA_FACT") == "1")
    lines, dsegs = list(tr["lines"]), list(segs)
    if tr["bonus"]:  # optional extra fact, spoken after the original content (review it before publishing!)
        t0 = segs[-1]["end"] + 0.4
        dsegs.append({"start": t0, "end": t0 + max(3.0, len(tr["bonus"]) / translate.CPS)})
        lines.append("معلومة إضافية: " + tr["bonus"])
    timeline, voice_end = dub.build_voice(dsegs, lines, WORK / "voice.wav", WORK)
    job = {"video": dv["path"], "voice": str(WORK / "voice.wav"), "voice_end": voice_end, "timeline": timeline,
           "hook": tr["hook"], "badge": BADGE.format(n=hist["counter"] + 1), "end_text": END_TEXT,
           "cover": ch.get("cover"), "logo_pos": ch.get("logo_pos"), "stamp": ch.get("stamp"),
           "brand": os.getenv("BRAND", "")}
    res = render.build(job, OUT)
    meta = upload.build_metadata(tr, END_TEXT)
    write_json(OUT / "metadata.json", {**meta, "source": v["url"], "bonus": tr["bonus"]})
    write_json(OUT / "transcript.json", [{"hindi": s["text"], "arabic": l} for s, l in zip(segs, tr["lines"])])
    return res, meta


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--channel", default="", help="channel name from channels.json")
    p.add_argument("--video", default="", help="process this YouTube URL instead of picking one")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--fetch-only", action="store_true", help="just download the next video (used by the fetch jobs)")
    p.add_argument("--from-fetched", default="", help="folder with the video made by --fetch-only")
    a = p.parse_args(argv)
    OUT.mkdir(exist_ok=True)
    WORK.mkdir(exist_ok=True)
    uploaded = None
    try:
        if a.fetch_only or not a.from_fetched:
            prepare_cookies()
        if a.fetch_only:
            fetch_only(a)
            return
        hist = load_history()
        found = load_fetched(a.from_fetched) if a.from_fetched else None
        if found:
            ch, v = found
        elif a.from_fetched:  # every download attempt failed: use files from inbox/ when there are some
            found = fetch.pick_inbox(hist)
            if not found:
                gha_error("YouTube blocked all download attempts from GitHub's servers. Run the workflow again later "
                          "(every run gets new servers, so new IP addresses).")
                raise RuntimeError("no downloaded video available")
            ch, v = found
        elif a.video:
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
                import upload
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
