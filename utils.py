"""Shared helpers: paths, logging, subprocess, JSON, retry, yt-dlp options."""
import json
import logging
import os
import random
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WORK = Path(os.getenv("WORK_DIR", ROOT / "work"))
OUT = Path(os.getenv("OUT_DIR", ROOT / "output"))
ASSETS = ROOT / "assets"
COOKIES = ROOT / "cookies.txt"
HISTORY = ROOT / "history.json"

USER_AGENTS = [
    "Mozilla/5.0 (X11; Linux x86_64; rv:128.0) Gecko/20100101 Firefox/128.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:130.0) Gecko/20100101 Firefox/130.0",
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10.15; rv:131.0) Gecko/20100101 Firefox/131.0",
    "Mozilla/5.0 (X11; Ubuntu; Linux x86_64; rv:132.0) Gecko/20100101 Firefox/132.0",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0",
]

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    datefmt="%H:%M:%S", stream=sys.stdout)
log = logging.getLogger("dubber")


def now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def write_json(path, data):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def run(cmd, timeout=None, check=True, cwd=None):
    """Run a command list and return the CompletedProcess (bytes). Raise with the stderr tail on failure."""
    cmd = [str(c) for c in cmd]
    p = subprocess.run(cmd, capture_output=True, timeout=timeout, cwd=cwd)
    if check and p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')[-1500:]}")
    return p


def probe(path):
    """Duration, size and audio presence of a media file."""
    p = run(["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", path])
    data = json.loads(p.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), {})
    return {"duration": float(data["format"].get("duration") or 0), "width": int(v.get("width", 0)),
            "height": int(v.get("height", 0)), "audio": any(s["codec_type"] == "audio" for s in data["streams"])}


def retry(fn, attempts=3, delays=(8, 25, 60), what="task"):
    """Call fn(attempt_index) up to `attempts` times with growing delays."""
    for i in range(attempts):
        try:
            return fn(i)
        except Exception as e:  # noqa: BLE001
            log.warning("%s failed (%d/%d): %s", what, i + 1, attempts, str(e)[:300])
            if i == attempts - 1:
                raise
            time.sleep(delays[min(i, len(delays) - 1)] + random.uniform(0, 3))


YT_CLIENTS = ("default", "mweb", "android_vr")   # mweb gets PO tokens from the bgutil helper, android_vr needs none


YT_NOTES = []   # distinct yt-dlp warnings of this run (shown in the final error so the cause is obvious)


class _YtLog:
    """Send yt-dlp warnings/errors to our log: they say exactly why a video cannot be downloaded."""
    def debug(self, msg):
        pass

    def info(self, msg):
        pass

    def warning(self, msg):
        text = " ".join(str(msg).split())
        log.warning("yt-dlp: %s", text[:400])
        if text[:150] not in YT_NOTES:
            YT_NOTES.append(text[:150])

    error = warning


def gha_error(message):
    """Show a message in the red 'Annotations' box at the top of the GitHub Actions run page."""
    print("::error title=Arabic Dubber::" + str(message).replace("%", " ").replace("\r", " ").replace("\n", "%0A")[:900],
          flush=True)


def ytdlp_opts(use_cookies=True, clients=YT_CLIENTS, **extra):
    """Base yt-dlp options. No custom User-Agent (yt-dlp must use the one that matches each YouTube client)."""
    opts = {"logger": _YtLog(), "noprogress": True, "retries": 5, "fragment_retries": 5, "socket_timeout": 30,
            "extractor_args": {"youtube": {"player_client": list(clients)}}}
    if use_cookies and COOKIES.exists():
        opts["cookiefile"] = str(COOKIES)
    if os.getenv("YTDLP_JS_RUNTIME"):
        opts["js_runtimes"] = {os.environ["YTDLP_JS_RUNTIME"]: {}}
    opts.update(extra)
    return opts


def set_output(key, value):
    """Expose a step output to GitHub Actions."""
    path = os.getenv("GITHUB_OUTPUT")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(f"{key}={value}\n")
