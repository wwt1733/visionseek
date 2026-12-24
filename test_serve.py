from fastapi.testclient import TestClient

from serve import create


class FakeIndex:
    rows = []

    def ask(self, q):
        if not q.strip():
            raise ValueError("no query")
        return {"question": q, "source": "local"}


def test_local_search():
    with TestClient(create(index=FakeIndex())) as c:
        assert c.get("/search", params={"q": "语义检索"}).json()["source"] == "local"
        assert c.get("/search", params={"q": " "}).status_code == 422
        assert c.get("/info").json()["custom"] is False
        assert c.get("/.cache/bge/tokenizer.json").status_code == 404
        assert c.get("/sample/recording.js").text.startswith("window.recording=")
        assert c.get("/", headers={"Host": "unexpected.invalid"}).status_code == 400


def test_custom_video_and_partial_content(tmp_path):
    video = tmp_path / "lecture.mp4"
    video.write_bytes(b"0123456789")
    with TestClient(create(video, FakeIndex())) as client:
        meta = client.get("/info").json()
        assert meta["custom"] and meta["name"] == video.name
        response = client.get("/video", headers={"Range": "bytes=3-6"})
        assert response.status_code == 206 and response.content == b"3456"
