"""CPU retrieval, evidence routing and exactly quoted responses."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
from onnxruntime import InferenceSession, SessionOptions
from tokenizers import Tokenizer

from ark import complete
from get_model import CACHE, HERE


class Encoder:
    def __init__(self):
        opts = SessionOptions()
        opts.intra_op_num_threads = 3
        opts.inter_op_num_threads = 1
        self.model = InferenceSession(
            str(CACHE / "model_quantized.onnx"),
            opts,
            providers=["CPUExecutionProvider"],
        )
        self.tok = Tokenizer.from_file(str(CACHE / "tokenizer.json"))
        if hasattr(self.tok, "compile"):
            from tokenizers import Padding, Truncation

            self.tok.truncation = Truncation(max_length=256)
            self.tok.padding = Padding()
            self.tok = self.tok.compile()
        else:
            self.tok.enable_truncation(max_length=256)
            self.tok.enable_padding()

    def encode(self, texts):
        items = self.tok.encode_batch(texts)
        fields = {
            "input_ids": "ids",
            "token_type_ids": "type_ids",
            "attention_mask": "attention_mask",
        }
        inputs = {
            i.name: np.asarray(
                [getattr(t, fields[i.name]) for t in items], dtype=np.int64
            )
            for i in self.model.get_inputs()
        }
        vector = self.model.run(None, inputs)[0][:, 0, :]
        return vector / np.maximum(np.linalg.norm(vector, axis=1, keepdims=True), 1e-10)


def grams(s):
    s = re.sub(r"[^\w]", "", s).lower()
    return set(s[i : i + 2] for i in range(len(s) - 1)) if len(s) > 1 else set(s)


def text_of(r):
    return f"{r['ocr']}。{r['caption']}"


def accepted(obj, candidates):
    if not isinstance(obj, dict) or set(obj) != {"id", "quote"}:
        return False
    if (
        type(obj["id"]) is not int
        or not isinstance(obj["quote"], str)
        or len(obj["quote"].strip()) < 3
    ):
        return False
    return any(r["id"] == obj["id"] and obj["quote"] in text_of(r) for r in candidates)


class Index:
    def __init__(self, rows, encoder=None):
        if not rows:
            raise ValueError("Empty index")
        self.rows = rows
        self.encoder = encoder or Encoder()
        self.docs = [text_of(r) for r in rows]
        self.vectors = np.vstack(
            [
                self.encoder.encode(self.docs[i : i + 12])
                for i in range(0, len(rows), 12)
            ]
        )
        self.by_text = [grams(d) for d in self.docs]
        self.by_sub = [grams(r["caption"]) for r in rows]

    @lru_cache(maxsize=128)
    def query_vector(self, q):
        return self.encoder.encode(["为这个句子生成表示以用于检索相关文章：" + q])[0]

    def rank(self, q, mode="hybrid"):
        terms = grams(q)
        if not terms:
            raise ValueError("Type a question")
        sets = self.by_sub if mode == "caption" else self.by_text
        word = np.array([len(t & terms) / len(terms) for t in sets])
        vec = (
            self.vectors @ self.query_vector(q)
            if mode in ("hybrid", "dense")
            else np.zeros(len(sets))
        )
        scores = (
            vec + 0.24 * word if mode == "hybrid" else vec if mode == "dense" else word
        )
        return [
            dict(
                self.rows[j],
                score=round(float(scores[j]), 4),
                semantic=round(float(vec[j]), 4),
                keyword=round(float(word[j]), 4),
            )
            for j in np.argsort(-scores, kind="stable")[:3]
            if scores[j] > 0
        ]

    def ask(self, q, cloud=False, model=complete):
        q = q.strip()
        if not q or len(q) > 200:
            raise ValueError("Question must be 1–200 characters")
        literal = self.rank(q, "caption")
        trace = ["字幕检索"]
        if (
            literal
            and literal[0]["keyword"] >= 0.8
            and (len(literal) == 1 or literal[1]["keyword"] < 0.5)
        ):
            hits = literal
        else:
            trace += ["读取画面文字", "BGE 与词项合并"]
            hits = self.rank(q)
        result = dict(question=q, hits=hits, trace=trace, answer=None, source="local")
        if not hits or (hits[0]["semantic"] < 0.50 and hits[0]["keyword"] < 0.20):
            trace.append("证据不足")
            result["hits"] = []
            return result
        choice = hits[0]
        result["answer"] = {
            "id": choice["id"],
            "quote": choice["caption"] or choice["ocr"],
        }
        if cloud:
            data = {
                "query": q,
                "sources": [dict(id=r["id"], text=text_of(r)) for r in hits],
            }
            try:
                obj, tokens = model(
                    '选择最相关的一条证据，返回 {"id":整数,"quote":"证据中的连续原文"}。引用不改字、不拼接、不扩写。',
                    data,
                )
                result["tokens"] = tokens
                if accepted(obj, hits):
                    result.update(answer=obj, source="ark")
                else:
                    result["source"] = "rejected"
            except Exception as err:
                result["source"] = "fallback-" + type(err).__name__
            trace.append("核对引用编号与原文")
        trace.append("定位时间戳")
        return result


def open_index(folder):
    return Index(json.loads((Path(folder) / "segments.json").read_text("utf8")))


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("question", nargs="?", default="为什么刚保存的数据读不出来")
    p.add_argument("--folder", type=Path, default=HERE / "runs")
    p.add_argument(
        "--live",
        action="store_true",
        help="send query and up to three evidence snippets to Ark",
    )
    a = p.parse_args()
    print(
        json.dumps(
            open_index(a.folder).ask(a.question, a.live), ensure_ascii=False, indent=2
        )
    )
