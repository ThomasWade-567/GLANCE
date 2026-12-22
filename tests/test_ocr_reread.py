"""低分放大重读（ocr_reread）的测试：用假的 RapidOCR 引擎，不需要加载模型。

运行：python -m tests.test_ocr_reread
"""

from types import SimpleNamespace

import numpy as np

from glance import ocr


def box(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


class FakeEngine:
    """整图识别给出 lines；只做识别（重读）时按顺序给出 rereads，并记下收到的图。"""

    def __init__(self, lines, rereads=()):
        self.lines = lines  # [(文字, 分数, 框)]
        self.rereads = list(rereads)
        self.crops = []

    def __call__(self, img, use_det=True, use_cls=True, use_rec=True, return_word_box=False):
        if use_det:
            return SimpleNamespace(txts=[l[0] for l in self.lines], scores=[l[1] for l in self.lines],
                                   boxes=[l[2] for l in self.lines], word_results=None)
        self.crops.append(img)
        text, score = self.rereads.pop(0) if self.rereads else ("", 0.0)
        return SimpleNamespace(txts=[text] if text else [], scores=[score] if text else [], boxes=None, word_results=None)


def make(engine, reread=0.8):
    o = ocr.OCR.__new__(ocr.OCR)  # 不加载真的模型
    o._engine, o.min_score, o.cls, o.reread = engine, 0.5, True, reread
    return o


IMG = np.full((100, 300, 3), 255, np.uint8)


def test_low_score_line_replaced():
    engine = FakeEngine([("He1lo w0rld", 0.6, box(10, 10, 110, 30)), ("Sure thing", 0.95, box(10, 50, 110, 70))],
                        rereads=[("Hello world", 0.93)])
    lines = make(engine).read(IMG)
    assert [(l.text, l.score) for l in lines] == [("Hello world", 0.93), ("Sure thing", 0.95)]
    assert len(engine.crops) == 1, "高分的行不重读"
    h, w = engine.crops[0].shape[:2]
    # 框 100x20，四周各留行高的 0.2（4 像素），再放大 2 倍
    assert (w, h) == ((100 + 8) * 2, (20 + 8) * 2)


def test_keep_original_when_reread_is_worse():
    engine = FakeEngine([("Maybe", 0.7, box(10, 10, 60, 30))], rereads=[("Mavbe", 0.65)])
    lines = make(engine).read(IMG)
    assert [(l.text, l.score) for l in lines] == [("Maybe", 0.7)]
    engine = FakeEngine([("Maybe", 0.7, box(10, 10, 60, 30))], rereads=[])  # 重读什么都没读到
    assert [(l.text, l.score) for l in make(engine).read(IMG)] == [("Maybe", 0.7)]


def test_reread_limit_lowest_first():
    rows = [(f"line {i}", 0.55 + i * 0.03, box(10, i * 12, 100, i * 12 + 10)) for i in range(7)]
    engine = FakeEngine(rows, rereads=[("x", 0.1)] * 10)
    make(engine).read(IMG)
    assert len(engine.crops) == ocr.REREAD_MAX == 5


def test_reread_off():
    engine = FakeEngine([("He1lo", 0.6, box(10, 10, 60, 30))], rereads=[("Hello", 0.99)])
    assert [l.text for l in make(engine, reread=0).read(IMG)] == ["He1lo"]
    assert engine.crops == []


def test_reread_setting():
    s = ocr.settings({"ocr_reread": 0})
    assert s.reread == 0.0 and ocr.settings({}).reread == ocr.DEFAULT_REREAD


def test_needs_clear_gain_and_skips_icons():
    """测试电脑实测：重读会把图标、符号编成别的字。只高一点不换；单个英文字母/数字、纯符号不重读；单个汉字照样重读。"""
    engine = FakeEngine([("Maybe", 0.7, box(10, 10, 60, 30))], rereads=[("Mavbe", 0.75)])
    assert [l.text for l in make(engine).read(IMG)] == ["Maybe"]  # 只高 0.05
    engine = FakeEngine([("6", 0.6, box(10, 10, 20, 30)), ("..*", 0.6, box(30, 10, 50, 30)),
                         ("案", 0.6, box(60, 10, 80, 30))], rereads=[("素材", 0.9)])
    assert [l.text for l in make(engine).read(IMG)] == ["6", "..*", "素材"]
    assert len(engine.crops) == 1
    engine = FakeEngine([("23", 0.66, box(10, 10, 40, 30))], rereads=[("☆", 0.86)])  # 换成纯符号的不要
    assert [l.text for l in make(engine).read(IMG)] == ["23"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
