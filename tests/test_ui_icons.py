"""认没有文字的图标：用画出来的图标跑真的模型（随程序附带），不需要屏幕。

运行：python -m tests.test_ui_icons
"""

import cv2
import numpy as np

from glance.ui_icons import Namer, candidates, prepare

NAMER = Namer()


def draw(scale: float = 1.0, dark: bool = False) -> np.ndarray:
    """一条工具栏：加号、关闭、菜单（三条横线）、播放，后面是一张空白。"""
    k = 4  # 先画大再缩小，边缘才像真的图标
    img = np.full((40 * k, 200 * k, 3), 30 if dark else 250, np.uint8)
    ink, t = (220,) * 3 if dark else (60,) * 3, 2 * k

    def line(x0, y0, x1, y1):
        cv2.line(img, (x0 * k, y0 * k), (x1 * k, y1 * k), ink, t)

    line(20, 12, 20, 28), line(12, 20, 28, 20)
    line(53, 13, 67, 27), line(67, 13, 53, 27)
    for y in (14, 20, 26):
        line(92, y, 108, y)
    cv2.fillPoly(img, [np.array([(134, 12), (134, 28), (148, 20)]) * k], ink)
    return cv2.resize(img, None, fx=scale / k, fy=scale / k, interpolation=cv2.INTER_AREA)


def test_names_and_places():
    for scale in (1.0, 1.5):
        for dark in (False, True):
            found = NAMER.find(draw(scale, dark), scale=scale)
            assert [f.name for f in found] == ["add", "close", "menu", "play"], (scale, dark, found)
            for f, x in zip(found, (20, 60, 100, 141)):
                assert abs(f.bbox[0] + f.bbox[2] / 2 - x * scale) <= 2 * scale and abs(f.bbox[1] + f.bbox[3] / 2 - 20 * scale) <= 2 * scale, f


def test_text_is_not_an_icon():
    img = np.full((60, 400, 3), 255, np.uint8)
    cv2.putText(img, "Open 12 files", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 30), 2, cv2.LINE_AA)
    assert NAMER.find(img, [(8, 15, 200, 48)]) == []


def test_icon_the_ocr_took_for_a_letter():
    """OCR 把加号认成一个字，或者和旁边的字框在一起：它单独站着，照样认；挨着别的字的不算。"""
    img = draw()
    assert "add" in [f.name for f in NAMER.find(img, [(10, 10, 31, 31)])]
    letters = np.full((40, 200, 3), 250, np.uint8)
    for x in range(12, 60, 11):
        letters[14:26, x:x + 8] = 60
    assert len(candidates(letters, [])) >= 5 and candidates(letters, [(10, 10, 62, 30)]) == []


def test_symbols_in_code_are_not_icons():
    """a + b 里的加号两边隔着一个空格：是字，不是图标。"""
    img = draw()
    img[14:26, 0:4] = img[14:26, 36:44] = 60  # 加号两边的字母
    assert "add" not in [f.name for f in NAMER.find(img, [(0, 8, 46, 32)])]


def test_many_plain_shapes_are_not_icons():
    """调色板的一排色块、轮播的页码：同一个简单形状多于 3 个就不报。"""
    img = np.full((60 * 4, 400 * 4, 3), 250, np.uint8)
    for x in range(20, 380, 40):
        cv2.circle(img, (x * 4, 30 * 4), 8 * 4, (60, 60, 60), 6)
    img = cv2.resize(img, (400, 60), interpolation=cv2.INTER_AREA)
    assert [f.name for f in NAMER.find(img[:, :80])] == ["circle"] * 2
    assert NAMER.find(img) == []


def test_nothing_to_see():
    assert prepare(np.full((20, 20, 3), 90, np.uint8)) is None
    assert NAMER.find(np.zeros((100, 200, 3), np.uint8)) == []
    assert candidates(np.zeros((3, 3, 3), np.uint8), []) == []


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
