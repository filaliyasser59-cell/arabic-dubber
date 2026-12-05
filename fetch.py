"""Step 1: pick the next unprocessed video from the friends' channels (round-robin) and download it."""
import os
import shutil

import yt_dlp

from utils import ROOT, WORK, log, probe, read_json, retry, ytdlp_opts

MAX_SECONDS = float(os.getenv("MAX_SECONDS", "175"))   # keeps the result inside the 3-minute Shorts limit
MIN_SECONDS = 8


class NoNewVideo(RuntimeError):
    """Every recent video of the channels was already processed (or failed twice): nothing to do today."""
# Download attempts: 1) cookies + clients with PO tokens  2) no cookies  3) cookies + TV / Safari-HLS clients
STRATEGIES = [dict(), dict(use_cookies=False), dict(clients=("tv", "web_safari"))]
DOWNLOADS = WORK / "downloads"
INBOX = ROOT / "inbox"                                  # video files you upload yourself (no YouTube needed)
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v")


def load_channels():
    chans = (read_json(ROOT / "channels.json", {}) or {}).get("channels", [])
    chans = [c for c in chans if c.get("url") and "REPLACE" not in c["url"]]
    if not chans:
        raise RuntimeError("channels.json has no real channel yet - put your friends' channel URLs in it")
    return chans


def video_info(url):
    with yt_dlp.YoutubeDL(ytdlp_opts(skip_download=True, ignore_no_formats_error=True)) as ydl:
        i = ydl.extract_info(url, download=False)
    return {"id": i["id"], "title": i.get("title") or "", "duration": i.get("duration") or 0,
            "url": f"https://www.youtube.com/watch?v={i['id']}"}


def _list_entries(url, limit, use_cookies=True):
    """Flat list of the videos of a channel tab (a channel page without a tab lists tabs - they are flattened)."""
    with yt_dlp.YoutubeDL(ytdlp_opts(use_cookies=use_cookies, extract_flat=True, skip_download=True, playlistend=limit)) as ydl:
        res = ydl.extract_info(url, download=False)
    out = []
    for e in (res or {}).get("entries") or []:
        if e and e.get("entries"):
            out += [x for x in e["entries"] if x]
        elif e:
            out.append(e)
    return out


def newest_unprocessed(ch, processed, limit=60, checks=12, deep=400):
    """Newest video of the channel that was not processed yet and fits the length window. Looks at the newest `limit`
    videos first and, when all of them were used already, digs deeper (up to `deep`) - a channel with hundreds of videos
    is never 'finished' just because its newest ones were done."""
    tab = ch.get("tab", "shorts")
    base = ch["url"].rstrip("/")
    urls = [base + (f"/{tab}" if tab else "")] + [f"{base}/{t}" for t in ("shorts", "videos") if f"{base}/{t}" != base + f"/{tab}"]
    max_s = float(ch.get("max_seconds", MAX_SECONDS))
    for url in urls:                                       # the configured tab first, other tabs only as a fallback
        for lim in (limit, deep):
            entries = []
            for use_cookies in (True, False):                      # expired cookies can break even a plain listing
                try:
                    entries = retry(lambda _a, u=url, c=use_cookies: _list_entries(u, lim, c), attempts=2, delays=(5, 15),
                                    what=f"list {ch['name']}")
                except Exception as e:  # noqa: BLE001
                    log.warning("listing %s failed (cookies=%s): %s", url, use_cookies, str(e)[:150])
                    continue
                if entries:
                    break
                log.warning("YouTube returned an EMPTY list for %s (cookies=%s)", url, use_cookies)
            if not entries:
                continue
            done = bad_len = checked = 0
            for e in entries:
                if not e.get("id"):
                    continue
                if e["id"] in processed:
                    done += 1
                    continue
                dur = e.get("duration")
                if dur is None and "/shorts" in url:    # Shorts are short by definition; the real length is checked after download
                    dur = MIN_SECONDS
                if dur is None:                          # flat listings of some tabs have no duration
                    if checked >= checks:
                        continue
                    checked += 1
                    try:
                        dur = video_info(f"https://www.youtube.com/watch?v={e['id']}")["duration"]
                    except Exception as err:  # noqa: BLE001
                        log.warning("cannot read %s: %s", e["id"], str(err)[:150])
                        continue
                if MIN_SECONDS <= dur <= max_s:
                    log.info("%s: %d listed, %d already used -> new video found", url, len(entries), done)
                    return {"id": e["id"], "title": e.get("title") or "", "duration": dur,
                            "url": f"https://www.youtube.com/watch?v={e['id']}"}
                bad_len += 1
            log.info("%s (newest %d): %d listed, %d already processed/failed, %d outside %d-%d s - nothing usable",
                     url, lim, len(entries), done, bad_len, MIN_SECONDS, max_s)
    return None


def pick_inbox(hist):
    """Oldest not-yet-processed video file in inbox/. Uses the settings of the first real channel (logo spots...)."""
    skip = set(hist["processed"]) | {k for k, n in hist.get("failed", {}).items() if n >= 2}
    for p in sorted(INBOX.glob("*")) if INBOX.exists() else []:
        if p.suffix.lower() in VIDEO_EXT and f"file:{p.name}" not in skip:
            try:
                base = dict(load_channels()[0])
            except RuntimeError:
                base = {}
            log.info("picked file from inbox: %s", p.name)
            return ({**base, "name": "inbox"},
                    {"id": f"file:{p.name}", "title": p.stem, "duration": 0, "url": "", "path": str(p)})
    return None


def pick_video(hist, only=""):
    """(channel, video): a file from inbox/ first, otherwise the least recently used channel with a new video."""
    found = pick_inbox(hist)
    if found:
        return found
    chans = load_channels()
    if only:
        chans = [c for c in chans if c["name"].lower() == only.lower()] or chans
    skip = set(hist["processed"]) | {k for k, n in hist.get("failed", {}).items() if n >= 2}  # give up after 2 failures
    for ch in sorted(chans, key=lambda c: hist["channel_last_used"].get(c["name"], "")):
        v = newest_unprocessed(ch, skip)
        if v:
            log.info("picked '%s' from %s", v["title"][:60], ch["name"])
            return ch, v
        log.info("no new video in %s", ch["name"])
    raise NoNewVideo("no new video found in any channel")


def download(video):
    """Download (<=1080p): 3 attempts with growing delays and a different strategy each time (see STRATEGIES)."""
    if video.get("path"):  # a local file from inbox/
        meta = probe(video["path"])
        if meta["duration"] > 180:
            raise RuntimeError(f"video is {meta['duration']:.0f} s - Shorts can be 3 minutes at most")
        return {**video, "duration": meta["duration"], "width": meta["width"], "height": meta["height"]}
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    GOOD_WIDTH = 700                      # a Short narrower than this is a low-quality stream: try another client

    def _go(attempt):
        opts = ytdlp_opts(**STRATEGIES[attempt % len(STRATEGIES)],
                          format="bv*[height<=1080]+ba/b[height<=1080]/bv*+ba/b",
                          merge_output_format="mp4",
                          noplaylist=True,
                          outtmpl=str(DOWNLOADS / "%(id)s.%(ext)s"),
                          concurrent_fragment_downloads=4)
        for old in DOWNLOADS.glob(f"{video['id']}.*"):
            old.unlink(missing_ok=True)
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(video["url"], download=True)
        p = next((p for p in sorted(DOWNLOADS.glob(f"{video['id']}.*")) if p.suffix in (".mp4", ".mkv", ".webm")), None)
        if p is None:
            raise RuntimeError("file missing after download")
        m = probe(p)
        short_side = min(m["width"], m["height"])
        log.info("download attempt %d: %dx%d", attempt + 1, m["width"], m["height"])
        if short_side < GOOD_WIDTH and attempt < len(STRATEGIES) - 1:
            keep = DOWNLOADS / f"best_{short_side}{p.suffix}"       # keep it as a fallback, then try the next client
            shutil.copy(p, keep)
            raise RuntimeError(f"only {short_side}p stream - trying another YouTube client for better quality")
        return info

    try:
        info = retry(_go, attempts=3, delays=(8, 25, 60), what=f"download {video['id']}")
    except Exception:
        spare = sorted(DOWNLOADS.glob("best_*"), key=lambda q: int(q.stem.split("_")[1]), reverse=True)
        if not spare:
            raise
        log.warning("using the best low-quality download we have: %s", spare[0].name)
        shutil.copy(spare[0], DOWNLOADS / f"{video['id']}{spare[0].suffix}")
        info = {"title": video["title"]}
    path = next((p for p in sorted(DOWNLOADS.glob(f"{video['id']}.*")) if p.suffix in (".mp4", ".mkv", ".webm")), None)
    if path is None:
        raise RuntimeError("file missing after download")
    meta = probe(path)
    log.info("downloaded %s (%dx%d, %.0f s)", video["id"], meta["width"], meta["height"], meta["duration"])
    return {**video, "title": info.get("title") or video["title"], "path": str(path), "duration": meta["duration"],
            "width": meta["width"], "height": meta["height"]}
