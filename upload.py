"""Step 6: Arabic title/description/hashtags + YouTube Data API upload."""
import os
import random
import re
import sys
import time

from utils import log


def hashtag(text):
    return "#" + re.sub(r"[^\w]", "", str(text).strip().replace(" ", "_"))


def make_hashtags(tr):
    out = []
    for t in ["Shorts", "حقائق"] + list(tr.get("hashtags", [])) + ["معلومات", "هل_تعلم", "ثقافة", "Facts"]:
        tag = hashtag(t)
        if len(tag) > 2 and tag.lower() not in {x.lower() for x in out}:
            out.append(tag)
        if len(out) == 8:
            break
    return out


def build_metadata(tr, end_text):
    """Arabic title (<70 chars), description and 8 hashtags. No reference to the original channel."""
    tags = make_hashtags(tr)
    title = re.sub(r"[<>]", "", tr["title"]).strip()[:68] or "حقيقة مدهشة"
    desc = f"{tr['description']}\n\n{end_text}\n\n" + " ".join(tags)
    return {"title": title, "description": re.sub(r"[<>]", "", desc)[:4800], "hashtags": tags,
            "tags": [t.lstrip("#").replace("_", " ") for t in tags] + ["حقائق مدهشة", "هل تعلم"]}


def _service():
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    missing = [k for k in ("YT_CLIENT_ID", "YT_CLIENT_SECRET", "YT_REFRESH_TOKEN") if not os.getenv(k)]
    if missing:
        raise RuntimeError("missing secrets: " + ", ".join(missing))
    creds = Credentials(None, refresh_token=os.environ["YT_REFRESH_TOKEN"], token_uri="https://oauth2.googleapis.com/token",
                        client_id=os.environ["YT_CLIENT_ID"], client_secret=os.environ["YT_CLIENT_SECRET"])
    return build("youtube", "v3", credentials=creds, cache_discovery=False)


def upload_video(path, meta, thumb=None):
    """Resumable upload (retries on 5xx). Returns {"id", "url"}; raises on failure so the caller keeps an Artifact."""
    from googleapiclient.errors import HttpError
    from googleapiclient.http import MediaFileUpload
    yt = _service()
    body = {"snippet": {"title": meta["title"], "description": meta["description"], "tags": meta["tags"],
                        "categoryId": "27", "defaultLanguage": "ar", "defaultAudioLanguage": "ar"},
            "status": {"privacyStatus": os.getenv("YT_PRIVACY", "public"), "selfDeclaredMadeForKids": False,
                       "embeddable": True}}
    req = yt.videos().insert(part="snippet,status", body=body, media_body=MediaFileUpload(
        str(path), mimetype="video/mp4", chunksize=8 * 1024 * 1024, resumable=True))
    resp, fails = None, 0
    while resp is None:
        try:
            _, resp = req.next_chunk()
        except (HttpError, OSError) as e:
            code = getattr(getattr(e, "resp", None), "status", 500)
            if code not in (500, 502, 503, 504) or fails >= 5:
                raise
            fails += 1
            log.warning("upload retry %d: %s", fails, str(e)[:150])
            time.sleep(2 ** fails + random.random())
    vid = resp["id"]
    if thumb:
        try:
            yt.thumbnails().set(videoId=vid, media_body=MediaFileUpload(str(thumb), mimetype="image/jpeg")).execute()
        except Exception as e:  # noqa: BLE001
            log.warning("thumbnail not set (Shorts often ignore custom covers): %s", str(e)[:150])
    return {"id": vid, "url": f"https://youtube.com/shorts/{vid}"}


if __name__ == "__main__":
    # One-time helper on your own computer: python upload.py --get-token client_secret.json
    if len(sys.argv) == 3 and sys.argv[1] == "--get-token":
        from google_auth_oauthlib.flow import InstalledAppFlow  # pip install google-auth-oauthlib
        flow = InstalledAppFlow.from_client_secrets_file(sys.argv[2], ["https://www.googleapis.com/auth/youtube.upload"])
        print("YT_REFRESH_TOKEN =", flow.run_local_server(port=0, access_type="offline", prompt="consent").refresh_token)
    else:
        print("usage: python upload.py --get-token client_secret.json")
