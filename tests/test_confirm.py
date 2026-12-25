"""两次确认（ocr_confirm）的测试：Confirmer 本身，以及管线识别线程用上它之后的效果。

运行：python -m tests.test_confirm
"""

import threading
import time

import numpy as np

from glance.backends import Frame
from glance.confirm import Confirmer
from glance.events import Emitter
from glance.layout import Line
from glance.pipeline import Captured, Region
from glance.selection import DENY, Selection
from tests.test_pipeline import EDITOR, fake_win, make, FakeBackend

FRAME = np.zeros((100, 200, 3), np.uint8)
BOX = (10, 10, 60, 20)
RECT = (0, 0, 100, 50)  # 识别的区域，盖住 BOX


def crop(pixels, box=BOX):
    l, t, r, b = box
    return pixels[t:b, l:r].copy()


def test_need_one_passes_everything():
    c = Confirmer(1)
    assert c.read(RECT, [("Hello", BOX, crop(FRAME), "a")], 0.0) == ["a"]
    assert c.pending == 0


def test_seen_twice_by_rereading():
    """同一位置、同样的字（空白不算）第二轮又读到：确认，给出第二次读到的。"""
    c = Confirmer(2)
    assert c.read(RECT, [("Hello world", BOX, crop(FRAME), "first")], 0.0) == []
    near = (12, 11, 62, 21)  # 位置差几个像素
    assert c.read(RECT, [("Helloworld", near, crop(FRAME, near), "second")], 0.5) == ["second"]
    assert c.pending == 0


def test_flash_dropped():
    """只出现一轮：同一块地方再读时变成别的字（或没了），丢掉，以后也不会报。"""
    c = Confirmer(2)
    c.read(RECT, [("He1lo wor1d", BOX, crop(FRAME), "bad")], 0.0)
    assert c.read(RECT, [("Hello world", BOX, crop(FRAME), "good")], 0.3) == []
    assert c.pending == 1  # 只剩 "good" 在等
    c = Confirmer(2)
    c.read(RECT, [("Boom", BOX, crop(FRAME), "bad")], 0.0)
    assert c.read(RECT, [], 0.3) == [] and c.pending == 0


def test_other_area_does_not_cancel():
    c = Confirmer(2)
    c.read(RECT, [("Hello", BOX, crop(FRAME), "a")], 0.0)
    c.read((100, 0, 200, 50), [], 0.3)  # 读的是别处
    assert c.pending == 1


def test_far_away_is_another_line():
    c = Confirmer(2)
    c.read(RECT, [("OK", BOX, crop(FRAME), "a")], 0.0)
    far = (10, 40, 60, 50)
    assert c.read(RECT, [("OK", BOX, crop(FRAME), "b"), ("OK", far, crop(FRAME, far), "c")], 0.3) == ["b"]
    assert c.pending == 1


def test_still_on_screen_confirms():
    """静止的字：下一轮（隔 gap 秒）最新一帧里像素一模一样，算又看到一轮。"""
    c = Confirmer(2, gap=0.1)
    c.read(RECT, [("Hello", BOX, crop(FRAME), "a")], 0.0)
    assert c.check(FRAME, 0.05) == [], "还没到下一轮"
    assert c.check(None, 0.2) == [], "没有画面不算"
    assert c.check(FRAME.copy(), 0.2) == ["a"]


def test_changed_pixels_wait_then_expire():
    c = Confirmer(2, gap=0.1, ttl=1.0)
    c.read(RECT, [("Hello", BOX, crop(FRAME), "a")], 0.0)
    moved = FRAME.copy()
    moved[15, 30] = 255
    assert c.check(moved, 0.5) == [] and c.pending == 1, "像素变了：先等重新识别"
    assert c.check(moved, 1.5) == [] and c.pending == 0, "太久没确认：丢掉"


def test_three_rounds():
    c = Confirmer(3, gap=0.1)
    c.read(RECT, [("Hello", BOX, crop(FRAME), "a")], 0.0)
    assert c.check(FRAME, 0.1) == []
    assert c.check(FRAME, 0.15) == [], "两轮之间也要隔 gap"
    assert c.check(FRAME, 0.2) == ["a"]


class SequenceOCR:
    """按顺序给出每次识别的结果。"""

    def __init__(self, results):
        self.results = list(results)

    def read(self, img):
        return self.results.pop(0)


def run_loop(confirm, regions, results, latest):
    events = []
    sel = Selection(DENY, [])
    ocr = SequenceOCR(results)
    pipe = make([FakeBackend()], sel, lambda: ocr, Emitter(events.append), fake_win([EDITOR]), ocr_confirm=confirm)
    pipe._latest = Captured(9, latest, 0.0, [EDITOR], None)
    t = threading.Thread(target=pipe._ocr_loop, args=(ocr,), daemon=True)
    t.start()
    for pixels in regions:
        pipe.regions.put(Region(1, pixels, 0, 0, [EDITOR], sel.keeps, time.time()))
        time.sleep(0.05)  # 读完一块再放下一块，不然还没读的会被换掉
    time.sleep(0.4)
    pipe._stop.set()
    t.join(1)
    return [e["text"] for e in events if e["type"] == "text"]


def test_pipeline_drops_flash():
    """动画中间那一帧读错了（只出现一轮），下一轮读对了、画面停在读对的样子：只报读对的。"""
    a = np.full((40, 80, 3), 30, np.uint8)
    b = np.full((40, 80, 3), 200, np.uint8)
    latest = np.zeros((100, 200, 3), np.uint8)
    latest[:40, :80] = b
    results = [[Line("He1lo wor1d", 10, 10, 60, 20, score=0.6)], [Line("Hello world", 10, 10, 60, 20, score=0.9)]]
    assert run_loop(2, [a, b], results, latest) == ["Hello world"]
    assert run_loop(1, [a, b], [list(r) for r in results], latest) == ["He1lo wor1d", "Hello world"], "1 = 不确认"


def test_settled_read_counts_as_two_rounds():
    assert Confirmer(2).read(RECT, [("Hello", BOX, crop(FRAME), "a")], 0.0, rounds=2) == ["a"]


class SlowOCR:
    """识别要很久；读出来的字由画面的亮度决定。"""

    def read(self, img):
        time.sleep(0.4)
        return [Line({50: "First page", 100: "Second page"}.get(int(img[15, 15, 0]), "Moving text"), 10, 10, 60, 20, score=0.9)]


def slow_texts(frame_at, seconds):
    """frame_at(秒) 给出那一刻的画面；返回报出来的字。"""
    t0 = time.monotonic()

    class Screen(FakeBackend):
        def latest(self):
            return Frame(np.full((100, 200, 3), frame_at(time.monotonic() - t0), np.uint8), time.monotonic())

    events = []
    pipe = make([Screen()], Selection(DENY, []), SlowOCR, Emitter(events.append), fake_win([EDITOR]))
    pipe.start()
    time.sleep(seconds)
    pipe.stop()
    pipe.check()
    return [e["text"] for e in events if e["type"] == "text"]


def test_text_read_after_the_picture_changed_is_kept():
    """识别比翻页慢：读完时画面已经换了，读对的字也要报。"""
    assert slow_texts(lambda t: 50 if t < 0.35 else 100, 1.6) == ["First page", "Second page"]


def test_moving_picture_is_read_twice():
    """画面一直在动、停不稳：隔一会儿再读一遍，两遍一样就报。"""
    assert "Moving text" in slow_texts(lambda t: 120 + int(t * 50) % 2 * 40, 3.4)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
