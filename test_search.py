import numpy as np
import pytest

from search import Index, accepted


class Fake:
    def encode(self, texts):
        return np.array([[0.0, 1.0] if "太阳" in s else [1.0, 0.0] for s in texts])


ROWS = [
    dict(id=0, second=2, caption="仅创建一笔订单", ocr="幂等控制"),
    dict(id=1, second=8, caption="消息排队", ocr="流量控制"),
]


def test_caption_route():
    result = Index(ROWS, Fake()).ask("消息排队")
    assert result["answer"]["id"] == 1 and "BGE 与词项合并" not in result["trace"]


def test_ocr_route():
    result = Index(ROWS, Fake()).ask("幂等")
    assert result["hits"][0]["second"] == 2 and "读取画面文字" in result["trace"]


def test_no_result_blocks_model():
    result = Index(ROWS, Fake()).ask(
        "太阳", True, lambda *_: pytest.fail("Unnecessary call")
    )
    assert result["answer"] is None and not result["hits"]


@pytest.mark.parametrize(
    "obj",
    [
        None,
        {},
        {"id": True, "quote": "消息排队"},
        {"id": 1, "quote": "幂等控制"},
        {"id": 9, "quote": "流量控制"},
        {"id": 0, "quote": "随意杜撰"},
    ],
)
def test_bad_quotes(obj):
    assert not accepted(obj, ROWS)
    assert (
        Index(ROWS, Fake()).ask("订单", True, lambda *_: (obj, 2))["source"]
        == "rejected"
    )


def test_valid_quote():
    assert accepted(dict(id=0, quote="创建一笔订单"), ROWS)
    assert (
        Index(ROWS, Fake()).ask(
            "订单", True, lambda *_: ({"id": 0, "quote": "幂等控制"}, 12)
        )["source"]
        == "ark"
    )


def test_timeout():
    def fail(*args):
        raise TimeoutError()

    assert (
        Index(ROWS, Fake()).ask("幂等", True, fail)["source"] == "fallback-TimeoutError"
    )


def test_real_cpu():
    from get_model import CACHE

    if not (CACHE / "model_quantized.onnx").exists():
        pytest.skip("Run get_model.py first")
    r = Index(ROWS).rank("为什么只能创建一笔订单")
    assert r and r[0]["id"] == 0 and r[0]["semantic"] > 0
