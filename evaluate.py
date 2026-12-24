import json

from get_model import HERE
from ingest import build, write_json
from search import open_index


def benchmark(index, labels):
    table = {}
    for mode in ["caption", "literal", "dense", "hybrid"]:
        rows = []
        for q, target in labels:
            if target is None:
                continue
            hits = index.rank(q, mode)
            times = [h["second"] for h in hits]
            rank = next(
                (i + 1 for i, x in enumerate(times) if target <= x < target + 6), 0
            )
            rows.append(dict(query=q, expected=target, predicted=times, rank=rank))
        table[mode] = dict(
            n=len(rows),
            top1=sum(r["rank"] == 1 for r in rows),
            top3=sum(r["rank"] > 0 for r in rows),
            mrr3=round(sum(1 / r["rank"] for r in rows if r["rank"]) / len(rows), 3),
            rows=rows,
        )
    return {
        "metrics": table,
        "examples": [index.ask(q) for q, _ in labels],
        "abstentions": [
            dict(query=q, abstain=index.ask(q)["answer"] is None)
            for q, t in labels
            if t is None
        ],
    }


if __name__ == "__main__":
    sample = HERE / "sample"
    rows, stats = build(
        sample / "course.mp4", sample / "course.srt", HERE / "runs" / "sample"
    )
    write_json(sample / "segments.json", rows)
    stats.pop("reused")
    index = open_index(sample)
    data = benchmark(index, json.loads((HERE / "questions.json").read_text("utf8")))
    data["extraction"] = stats
    write_json(sample / "result.json", data)
    print(stats)
    for k, r in data["metrics"].items():
        print(k, r["top1"], r["top3"], r["mrr3"])
    print(data["abstentions"])
