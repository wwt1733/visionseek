"""Serve either the demo or a single user-selected video and its local index."""

import argparse
from pathlib import Path
from threading import Lock

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from get_model import HERE
from ingest import build
from search import open_index


def create(video=None, index=None):
    app = FastAPI(title="VisionSeek")
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )
    lock = Lock()
    custom = video is not None
    track = video or HERE / "sample/course.mp4"
    idx = index or open_index(HERE / "sample")

    @app.get("/")
    def home():
        return FileResponse(HERE / "index.html")

    @app.get("/sample/recording.js")
    def recording():
        return FileResponse(HERE / "sample/recording.js", media_type="text/javascript")

    @app.get("/video")
    def view():
        return FileResponse(track)

    @app.get("/info")
    def info():
        return {"custom": custom, "name": track.name, "segments": idx.rows}

    @app.get("/search")
    def search(q: str):
        try:
            with lock:
                return idx.ask(q)
        except ValueError:
            raise HTTPException(422, "请输入 1 至 200 字的问题。") from None

    return app


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--video", type=Path)
    p.add_argument("--srt", type=Path)
    p.add_argument("--step", type=float, default=2)
    args = p.parse_args()
    index = None
    if args.video:
        if args.video.suffix.lower() not in {".mp4", ".webm", ".mov", ".m4v"}:
            p.error("Unsupported local video")
        srt = args.srt or args.video.with_suffix(".srt")
        if args.srt and not args.srt.exists():
            p.error("Missing SRT file")
        if not 0.5 <= args.step <= 60:
            p.error("Sample every 0.5–60 seconds")
        where = HERE / "runs"
        _, stats = build(args.video, srt if srt.exists() else None, where, args.step)
        print(stats)
        index = open_index(where)
    uvicorn.run(
        create(args.video, index), host="127.0.0.1", port=8765, access_log=False
    )
