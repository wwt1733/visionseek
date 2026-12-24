import pytest
from PIL import Image

import ingest


def test_subtitles(tmp_path):
    sub = tmp_path / "a.srt"
    sub.write_text("\ufeff1\n00:01:02,200 --> 00:01:04,040\n第一行\n第二行", "utf8")
    assert ingest.parse_srt(sub) == [(62.2, 64.04, "第一行 第二行")]
    sub.write_text("1\n00:00:04,000 --> 00:00:01,000\nbad", "utf8")
    with pytest.raises(ValueError):
        ingest.parse_srt(sub)


def test_resume_after_interruption(tmp_path, monkeypatch):
    def stream(*args):
        for t, c in [(0, "white"), (2, "white"), (4, "black")]:
            yield t, Image.new("RGB", (80, 80), c)

    monkeypatch.setattr(ingest, "frames", stream)
    calls = []

    def step(x):
        calls.append(1)
        if len(calls) == 2:
            raise RuntimeError("interrupted")
        return [(None, "识别结果", 0.95)], None

    with pytest.raises(RuntimeError):
        ingest.build("", None, tmp_path, recognizer=step)
    rows, s = ingest.build("", None, tmp_path, recognizer=step)
    assert s == dict(sampled=3, kept=2, reused=1) and len(calls) == 3
    assert rows[1]["second"] == 4


def test_same_slide_new_caption(tmp_path, monkeypatch):
    slide = Image.new("RGB", (70, 70), "white")
    monkeypatch.setattr(ingest, "frames", lambda *a: [(0, slide), (2, slide)])
    s = tmp_path / "subs.srt"
    s.write_text(
        "1\n00:00:00,000 --> 00:00:02,000\n甲\n\n2\n00:00:02,000 --> 00:00:04,000\n乙",
        "utf8",
    )
    rows, _ = ingest.build("", s, tmp_path, recognizer=lambda x: ([], None))
    assert [r["caption"] for r in rows] == ["甲", "乙"]
