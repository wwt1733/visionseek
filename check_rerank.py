"""Send two distinct synthetic benchmark questions. Never runs during test collection."""

import argparse
import json

from get_model import HERE
from ingest import write_json
from search import accepted, open_index


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--live",
        action="store_true",
        help="Two paid Ark requests on the bundled sample",
    )
    args = p.parse_args()
    if not args.live:
        p.error("Explicit --live required")
    root = HERE / "sample"
    index = open_index(root)
    out = HERE / "runs" / "rerank"
    out.mkdir(parents=True, exist_ok=True)
    labels = json.loads((HERE / "questions.json").read_text("utf8"))
    for pos in [6, 12]:
        path = out / f"{pos}.json"
        if path.exists():
            print("Existing result retained", pos)
            continue
        q, second = labels[pos]
        result = index.ask(q, cloud=True)
        if result["answer"] is None:
            raise RuntimeError("No indexed evidence")
        chosen = next(h for h in result["hits"] if h["id"] == result["answer"]["id"])
        assert accepted(result["answer"], result["hits"])
        report = dict(
            query=q,
            source=result["source"],
            quote=result["answer"]["quote"],
            first=result["hits"][0]["second"],
            chosen=chosen["second"],
            expected=second,
            tokens=result.get("tokens"),
        )
        write_json(path, report)
        print(report, flush=True)
        if result["source"].startswith("fallback"):
            break


if __name__ == "__main__":
    run()
