import json

from get_model import HERE


def test_benchmark():
    data = json.loads((HERE / "sample/result.json").read_text("utf8"))
    labels = json.loads((HERE / "questions.json").read_text("utf8"))
    assert len(data["examples"]) == len(labels)
    for m in data["metrics"].values():
        assert m["n"] == len(m["rows"]) == sum(t is not None for q, t in labels)
        ranks = []
        for r in m["rows"]:
            assert [r["query"], r["expected"]] in labels
            hits = [
                i + 1
                for i, x in enumerate(r["predicted"])
                if r["expected"] <= x < r["expected"] + 6
            ]
            assert r["rank"] == (hits or [0])[0]
            ranks.append(r["rank"])
        assert m["top1"] == ranks.count(1)
        assert m["top3"] == sum(r > 0 for r in ranks)
        assert m["mrr3"] == round(sum(1 / r for r in ranks if r) / len(ranks), 3)
    assert len(data["abstentions"]) == sum(t is None for q, t in labels)
