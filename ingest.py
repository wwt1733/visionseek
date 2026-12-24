"""Time-aligned subtitle + keyframe extraction with a resumable OCR cache."""

import hashlib
import json
import re
from pathlib import Path

import av
import numpy as np

from get_model import HERE


def parse_srt(path):
    def seconds(t):
        h, m, s = map(float, t.replace(",", ".").split(":"))
        return h * 3600 + m * 60 + s

    if not path:
        return []
    items = []
    for block in re.split(r"\n\s*\n", Path(path).read_text("utf-8-sig").strip()):
        parts = block.splitlines()
        if not parts:
            continue
        i = 1 if parts[0].isdigit() else 0
        if len(parts) <= i + 1:
            raise ValueError("Missing SRT time or text")
        a, b = map(seconds, parts[i].split(" --> "))
        if not 0 <= a < b:
            raise ValueError("Check SRT times")
        items.append((a, b, " ".join(parts[i + 1 :])))
    return sorted(items)


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(path)


def frames(video, step, boundaries=()):
    if step <= 0:
        raise ValueError("Positive interval required")
    changes = iter(sorted(set(boundaries)))
    boundary = next(changes, float("inf"))
    with av.open(str(video)) as source:
        target = 0
        offset = None
        for frame in source.decode(video=0):
            if frame.time is None:
                continue
            if offset is None:
                offset = frame.time
            t = round(float(frame.time) - offset, 3)
            if t < target and t < boundary:
                continue
            while boundary <= t:
                boundary = next(changes, float("inf"))
            if t >= target:
                target = t + step
            image = frame.to_image().convert("RGB")
            image.thumbnail((1280, 800))
            yield t, image


def build(video, subs, output, step=2, recognizer=None):
    caps = parse_srt(subs)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "cache.json"
    done = json.loads(cache.read_text("utf8")) if cache.exists() else {}
    engine = recognizer
    rows = []
    last = None
    count = cached = 0
    boundaries = (time for start, end, _ in caps for time in (start, end))
    cursor = 0
    active = []
    for sec, image in frames(video, step, boundaries):
        count += 1
        while cursor < len(caps) and caps[cursor][0] <= sec:
            active.append(caps[cursor])
            cursor += 1
        active = [cue for cue in active if sec < cue[1]]
        caption = " ".join(txt for _, _, txt in active)
        thumbnail = np.array(image.convert("L").resize((64, 36)), dtype=float)
        if (
            last is not None
            and rows[-1]["caption"] == caption
            and sec - rows[-1]["second"] < 10
            and np.abs(thumbnail - last).mean() < 2.2
        ):
            continue
        last = thumbnail
        digest = hashlib.sha256(b"ocr-1" + image.tobytes()).hexdigest()
        if digest not in done:
            if engine is None:
                from rapidocr_onnxruntime import RapidOCR

                engine = RapidOCR(intra_op_num_threads=3, inter_op_num_threads=1)
            found, _ = engine(np.ascontiguousarray(np.asarray(image)[:, :, ::-1]))
            done[digest] = [s for _, s, conf in (found or []) if float(conf) >= 0.52]
            write_json(cache, done)
        else:
            cached += 1
        rows.append(
            {
                "id": len(rows),
                "second": sec,
                "caption": caption,
                "ocr": " · ".join(done[digest]),
            }
        )
    if not rows:
        raise ValueError("No timestamped frames")
    write_json(output / "segments.json", rows)
    return rows, dict(sampled=count, kept=len(rows), reused=cached)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "video", nargs="?", type=Path, default=HERE / "sample/course.mp4"
    )
    parser.add_argument("--srt", type=Path)
    parser.add_argument("--step", type=float, default=2)
    args = parser.parse_args()
    srt = args.srt or args.video.with_suffix(".srt")
    rows, stats = build(
        args.video, srt if srt.exists() else None, HERE / "runs", args.step
    )
    print(stats)
