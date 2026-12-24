"""Fetch a pinned CPU model. No network on import or when using the app."""

import hashlib
import ssl
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / ".cache" / "bge"
REV = "75c43b069aac4d136ba6bc1122f995fedcfd2781"
FILES = {
    "tokenizer.json": "48cea5d44424912a6fd1ea647bf4fe50b55ab8b1e5879c3275f80e339e8fae26",
    "onnx/model_quantized.onnx": "15b717c382bcb518ba457b93ea6850ede7f4f1cd8937454aa06972366cd19bcc",
}


def fetch():
    CACHE.mkdir(parents=True, exist_ok=True)
    for file, expected in FILES.items():
        dest = CACHE / Path(file).name
        if dest.exists() and hashlib.sha256(dest.read_bytes()).hexdigest() == expected:
            continue
        url = f"https://huggingface.co/Xenova/bge-small-zh-v1.5/resolve/{REV}/{file}"
        with urllib.request.urlopen(
            url, timeout=100, context=ssl.create_default_context()
        ) as res:
            data = res.read(30_000_000)
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch for {file}")
        dest.write_bytes(data)


if __name__ == "__main__":
    fetch()
    print("Local model ready")
