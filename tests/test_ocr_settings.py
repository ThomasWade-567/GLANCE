"""OCR 设置（ocr_threads / ocr_cls / ocr）的测试。不需要加载 OCR 模型。

运行：python -m tests.test_ocr_settings
"""

from pathlib import Path
import tempfile

import cv2
import numpy as np

from glance import bench, ocr
from glance.layout import Line


def test_defaults():
    s = ocr.settings({})
    assert (s.threads, s.cls, s.mode, s.min_side, s.reread, s.confirm) == (4, False, "full", 0, 0.8, 2)
    v03 = ocr.settings({"ocr_threads": 0, "ocr_cls": True, "ocr_min_side": 736, "ocr_reread": 0, "ocr_confirm": 1, "ocr_device": "cpu"})
    assert v03 == ocr.V03


def test_values():
    s = ocr.settings({"ocr_threads": 2, "ocr_cls": True, "ocr": "rules", "ocr_min_side": 0, "ocr_reread": 0.7, "ocr_confirm": 3})
    assert (s.threads, s.cls, s.mode, s.min_side, s.reread, s.confirm) == (2, True, "rules", 0, 0.7, 3)


def test_bad_values():
    for config, word in [({"ocr_threads": -1}, "ocr_threads"), ({"ocr_threads": True}, "ocr_threads"),
                         ({"ocr_threads": "2"}, "ocr_threads"), ({"ocr_cls": "no"}, "ocr_cls"), ({"ocr": "some"}, "ocr"), ({"ocr_min_side": -1}, "ocr_min_side"),
                         ({"ocr_reread": 1.5}, "ocr_reread"), ({"ocr_reread": True}, "ocr_reread"), ({"ocr_reread": "0.8"}, "ocr_reread"),
                         ({"ocr_confirm": 0}, "ocr_confirm"), ({"ocr_device": "gpu"}, "ocr_device"), ({"ocr_confirm": 2.0}, "ocr_confirm"), ({"ocr_confirm": True}, "ocr_confirm")]:
        try:
            ocr.settings(config)
        except ValueError as e:
            assert word in str(e), (word, str(e))
        else:
            raise AssertionError(f"应该报错：{config}")


class FakeOCR:
    """新设置（cls 关）比 v0.3 设置少认出一行。"""

    def __init__(self, s):
        self.s = s

    def read(self, img):
        lines = [Line("Hello world", 10, 10, 60, 22, score=0.9)]
        if self.s.cls:
            lines.append(Line("Only old", 10, 40, 60, 52, score=0.9))
        return lines

    def read_roi(self, img, lines=1):
        return "Hello world", 0.9


def test_bench_ocr_compares():
    with tempfile.TemporaryDirectory() as d:
        for i in range(2):
            cv2.imwrite(str(Path(d) / f"{i}.png"), np.full((80, 120, 3), 255, np.uint8))
        out = []
        res = bench.bench_ocr(Path(d), ocr.Settings(threads=2, cls=False), out=out.append, make_ocr=FakeOCR)
    whole = res["whole"]
    assert whole["old"][2] == 4 and whole["new"][2] == 2
    assert whole["only_old"] == {"Only old": 2} and not whole["only_new"]
    assert res["regions"]["old"][2] == 8  # 每张图切 2 块，每块 v0.3 设置认出 2 行
    assert res["roi"]["count"] == 4 and res["roi"]["same"] == 2  # 每张图 2 行，只有 Hello world 对得上
    assert any("Only old" in line for line in out)


def test_bench_ocr_empty_folder():
    with tempfile.TemporaryDirectory() as d:
        out = []
        assert bench.bench_ocr(Path(d), ocr.Settings(), out=out.append, make_ocr=FakeOCR) is None and out


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("ok")
