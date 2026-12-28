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


PITCH, STEP = 10, 20
ROWS = ["[1/9] packed box-07 for shelf B, 9 items", "[2/9] packed box-31 for shelf C, 4 items", "[3/9] packed box-55 for shelf A, 7 items"]


def pieces(rows, height=30):
    """「找文字」给出的碎片：框比行距高，单个的「B,」这种没找到。"""
    out = []
    for i, row in enumerate(rows):
        x, middle = 10, 20 + i * STEP
        for word in row.split(" "):
            if len(word) > 2:
                out.append((word, 0.95, box(x, middle - height // 2, x + len(word) * PITCH, middle + height // 2)))
            x += (len(word) + 1) * PITCH
    return out


class RowEngine(FakeEngine):
    """整行重读时，按行给出文字和每个字的位置。widths：每个字多宽。"""

    def __init__(self, rows, widths=lambda ch: PITCH, **kw):
        super().__init__(pieces(rows, **kw))
        self.rows, self.widths = list(rows), widths

    def recognize_txt(self, crops):
        self.crops += crops
        out = []
        for img in crops:
            text = next(row for i, row in enumerate(self.rows) if i == img[0, 0, 0])  # 每行的底色是行号
            x, cols = 0, []
            for ch in text:
                if ch != " ":
                    cols.append(x + self.widths(ch) / 2)
                x += self.widths(ch)
            out.append((text, 0.97, SimpleNamespace(word_cols=[cols], line_txt_len=img.shape[1])))
        return SimpleNamespace(txts=[o[0] for o in out], scores=[o[1] for o in out], word_results=[o[2] for o in out])


def rows_image(n=3):
    img = np.zeros((100, 500, 3), np.uint8)
    for i in range(n):
        img[10 + i * STEP:10 + (i + 1) * STEP + 1] = i
    return img


def test_broken_terminal_rows_are_read_whole():
    engine = RowEngine(ROWS)
    lines = make(engine).read(rows_image())
    assert [l.text for l in ocr.merge_lines(lines)] == ROWS
    assert len(engine.crops) == 3 and all(abs(l.pitch - PITCH) < 0.5 for l in lines)


def test_ordinary_font_keeps_its_pieces():
    engine = RowEngine(ROWS, widths=lambda ch: 4 if ch in "il[]/ 1," else 13)  # 菜单、表格：宽窄随字母变
    lines = make(engine).read(rows_image())
    assert [l.text for l in lines] == [p[0] for p in pieces(ROWS)]


def test_very_wide_rows():
    """2560 宽的屏幕上，一行又宽又矮：走 RapidOCR 的完整流程会缩成 0 高而出错，所以要直接交给「认字」。"""
    rows = [" ".join([r] * 6) for r in ROWS]
    engine = RowEngine(rows)
    img = np.zeros((100, 2560, 3), np.uint8)
    for i in range(3):
        img[10 + i * STEP:10 + (i + 1) * STEP + 1] = i
    whole = FakeEngine.__call__

    def only_whole_pictures(self, img, use_det=True, **kw):
        assert use_det, "整行不能走完整流程"
        return whole(self, img, use_det, **kw)

    engine.__class__ = type("Strict", (RowEngine,), {"__call__": only_whole_pictures})
    assert [l.text for l in ocr.merge_lines(make(engine).read(img))] == rows
    assert engine.crops and all(c.shape[1] > 2000 for c in engine.crops)


MENU = ["File Edit Render Window Help", "Modeling Sculpting Shading", "Texture Paint Rendering",
        "Object Select Add Mesh", "Location Rotation Scale"]


def test_one_even_looking_menu_row_is_not_enough():
    """普通字体的菜单里碰巧有一行排得匀：多数行不匀，就都不拼。"""
    engine = RowEngine(MENU)
    normal = engine.recognize_txt

    def recognize_txt(crops):
        res = normal(crops)
        for img, words in zip(crops, res.word_results):
            if img[0, 0, 0] != 0:  # 除第一行外，字有宽有窄
                words.word_cols[0] = [c + (6 if i % 3 == 0 else -4) for i, c in enumerate(words.word_cols[0])]
        return res

    engine.recognize_txt = recognize_txt
    assert [l.text for l in make(engine).read(rows_image(5))] == [p[0] for p in pieces(MENU)]
    assert engine.crops


def test_menu_with_uneven_row_steps_is_not_reread():
    """菜单分几组、行距有大有小，不像终端：根本不去重读。"""
    engine = RowEngine(MENU)
    move = [0, 3, 14, 17, 34]
    row = {p[0]: i for i, r in enumerate(MENU) for p in pieces([r])}
    engine.lines = [(t, s, [[x, y + move[row[t]]] for x, y in b]) for t, s, b in engine.lines]
    assert [l.text for l in make(engine).read(rows_image(5))] == [p[0] for p in pieces(MENU)]
    assert engine.crops == []


def test_failure_keeps_the_pieces():
    engine = RowEngine(ROWS)
    engine.recognize_txt = lambda crops: 1 / 0
    assert [l.text for l in make(engine).read(rows_image())] == [p[0] for p in pieces(ROWS)]


def test_stray_underscore_from_the_next_row_is_dropped():
    engine = RowEngine(["_" + r for r in ROWS])
    engine.lines = pieces(ROWS)
    assert [l.text for l in make(engine).read(rows_image())] == ROWS


def test_loose_rows_are_not_read_again():
    engine = RowEngine(ROWS, height=14)  # 行距比框高大得多：普通网页
    make(engine).read(rows_image())
    assert engine.crops == []


def test_row_reaches_to_the_end_of_the_ink():
    img = np.full((20, 300, 3), 255, np.uint8)
    img[5:15, 40:100] = img[5:15, 130:180] = img[5:15, 260:280] = 0
    assert ocr._ink(img, 50, 90, 40) == (38, 182)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
