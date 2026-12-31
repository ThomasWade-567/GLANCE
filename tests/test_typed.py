"""一个字一个字打出来的一行（typed.Typed）：停住后报完整的一行，不刷屏，也不漏验证码。"""

import dataclasses
import threading
import time

import numpy as np
import pytest

from glance import mask
from glance.events import Emitter
from glance.figures import QUIET_S
from glance.layout import Line
from glance.mask import HIDDEN
from glance.pipeline import Captured, Region
from glance.selection import DENY, Selection
from glance.typed import EVERY_S, Typed
from tests.test_pipeline import EDITOR, FakeBackend, fake_win, make

BOX = (60, 40, 90, 60)
ROW = (10, 40, 90, 60)
BLANK = np.zeros((20, 30, 3), np.uint8)


def picture(left, right):
    p = BLANK.copy()
    p[:, left:right] = 255
    return p


def due(t, now, pixels=BLANK):
    return t.due(now, lambda box: pixels, lambda box: None)


def test_waits_until_typing_stops():
    t = Typed()
    for i in range(5):
        t.wait(BOX, float(i))
        assert due(t, i * 1.0, picture(0, 5 + i * 5)) == []
    assert due(t, 4.0 + QUIET_S - 0.1, picture(0, 25)) == []
    assert [p.since for p in due(t, 4.0 + QUIET_S, picture(0, 25))] == [4.0]
    assert due(t, 9.0) == []


def test_blinking_caret():
    t = Typed()
    t.wait(BOX, 0.0)
    for i in range(4):  # 光标一直在闪，也算停住了
        got = due(t, i * 0.5, picture(20, 20 + i % 2 * 3))
        assert got == []
    assert due(t, 2.0, picture(20, 23))
    for i in range(20):  # 之后还在闪：不再重读
        now = 20.0 + i
        t.wait(BOX, now)
        assert due(t, now, picture(20, 20 + i % 2 * 3)) == []


def test_caret_blinking_beside_the_text():
    """打字的地方和右边光标的地方合成一块；光标每闪一次都会再来一次 wait，不能把计时清零，也不能只剩光标。"""
    t = Typed()
    t.wait(BOX, 0.0)
    assert due(t, 0.0) == []
    caret = (80, 40, 110, 60)
    got = []
    for i in range(1, 8):
        t.wait(caret, i * 0.5)
        got += due(t, i * 0.5, np.pad(picture(20, 20 + i % 2 * 3), ((0, 0), (0, 20), (0, 0))))
    assert [p.box for p in got] == [(60, 40, 110, 60)]


def test_two_rows_stay_two_places():
    t = Typed()
    t.wait((60, 40, 90, 60), 0.0)
    t.wait((60, 49, 90, 69), 1.0)
    assert len(t._waiting) == 2


def test_same_place_at_most_once_every_while():
    t = Typed()
    t.wait(BOX, 0.0)
    assert due(t, 0.0) == [] and due(t, 2.0)
    more = picture(0, 20)
    t.wait(BOX, 3.0)
    assert due(t, 3.0, more) == [] and due(t, 6.0, more) == []
    assert due(t, 2.0 + EVERY_S, more)


def test_rows_beside_are_read_along():
    """反正要重读这一片：旁边停住了的一起读，刚重读过、还没满 EVERY_S 的也算；离得远的不算。"""
    t, far = Typed(), (60, 900, 90, 920)
    t.wait(BOX, 0.0)
    assert due(t, 0.0) == [] and due(t, 2.0)
    more = picture(0, 20)
    for box in (BOX, (60, 100, 90, 120), far):
        t.wait(box, 3.0)
    assert due(t, 3.0, more) == []
    assert [p.box for p in due(t, 5.0, more)] == [BOX, (60, 100, 90, 120)]
    assert t.due(5.0, lambda b: more, lambda b: None, True, (0, 40, 30, 60)) == []
    assert [p.box for p in t.due(5.0, lambda b: more, lambda b: None, True, (0, 880, 30, 900))] == [far]


@pytest.mark.parametrize("old,new,want", [
    ("", "午饭自己带，在湖边野餐", True),
    ("午饭", "午饭自己带，在湖边野餐", True),
    ("午饭自己带，在湖边野餐", "午饭自己带,在湖边野餐", False),  # 只是标点读得不一样
    ("午饭自己带，在湖边野餐", "午饭自己带", False),
    ("天先写到这里，明天接着写完剩下的。", "今天先写到这里，明天接着写完剩下的。", True),  # 以前只报了半句
    ("今天先写到这里，明天接着写", "今天先写到这里，明天接着写。", False),
    ("今天先写到这里，明天接着写", "今天先写到这里，明天接着写l", False),  # 光标
    ("已处理 1000 个", "已处理 1083 个", False),  # 归 figures.Updates 管
    ("", "验证 482913", False),
    ("", "A7K9Q2", False),
    ("", "请输入 A7K9Q2", False),
    ("", "KXQPT", False),
    ("", "a7k9q2", False),
    ("", "python3 basket.py", True),
])
def test_what_is_reported(old, new, want):
    t = Typed()
    if old:
        t.remember(old, ROW)
    assert t.changed(new, ROW, True, 0.0) is want


class TypedOCR:
    """整行读得到；只读一小块时，只读到右边那一截。"""

    def __init__(self, rows, part):
        self.rows, self.part = rows, part

    def read(self, pixels):
        if pixels.shape[1] >= 300:
            return [Line(text, 20, y, 280, y + 20, 0.95) for text, y in self.rows]
        return [Line(self.part, 0, 10, pixels.shape[1] - 12, 30, 0.95)] if self.part else []


def run(rows, part, changed=(200, 260), told=()):
    mask._known.clear()
    out, ocr = [], TypedOCR(rows, part)
    window = dataclasses.replace(EDITOR, rect=(0, 0, 300, 100))
    pipe = make([FakeBackend()], Selection(DENY, []), lambda: ocr, Emitter(out.append), fake_win([window]))
    pipe.monitor = {"left": 0, "top": 0, "width": 300, "height": 100}
    pipe.screens = [(1, pipe.monitor)]
    for text, box in told:
        pipe.typed.remember(text, box)
    screen = np.zeros((100, 300, 3), np.uint8)
    pipe._latest = Captured(1, screen, 0.0, [window], None, wall=time.time())
    pipe._read_region(ocr, Region(1, screen[30:75, changed[0]:changed[1]].copy(), changed[0], 30, [window], None, time.time(), still=True))
    for _ in range(2):
        for e in pipe._read_updates(ocr, pipe._latest):
            pipe._emit_text(e)
        for p in pipe.typed._waiting:
            p.still -= QUIET_S
    return [e["text"] for e in out]


@pytest.mark.parametrize("part", ["野餐", None])
def test_pipeline_reports_the_whole_line(part):
    assert run([("午饭自己带，在湖边野餐", 40)], part) == ["午饭自己带，在湖边野餐"]


def test_pipeline_reports_the_line_left_of_the_caret():
    assert run([("rows = []", 40)], None, changed=(284, 300)) == ["rows = []"]


def test_pipeline_mends_a_line_reported_in_pieces():
    """上面那行只报过半截：重读下面那行时顺带读到完整的，也报。没报过的、报过完整的都不管。"""
    rows = [("python -m pytest -q", 10), ("rows = []", 40)]
    assert run(rows, None, told=[("pytest -q", (150, 10, 280, 30))]) == ["python -m pytest -q", "rows = []"]
    assert run(rows, None) == ["rows = []"]
    assert run(rows, None, told=[("python -m pytest -q", (20, 10, 280, 30))]) == ["rows = []"]
    assert run([("短信验证 482913", 10), ("rows = []", 40)], None, told=[("短信验证", (20, 10, 100, 30))]) == ["rows = []"]


def test_pipeline_does_not_leak_what_was_typed():
    assert run([("短信验证码", 10), ("482913", 40)], "913") == []
    assert run([("登录密码：hunter2pass", 40)], "pass") == ["登录密码：" + HIDDEN]


@pytest.mark.parametrize("lines,want", [
    ([("with open(path)", 0, 14), ("rows = list()", 20, 44)], ["rows = list()"]),  # 上面那行只有半截
    ([("rows = list()", 0, 60)], ["rows = list()"]),  # 只有这一行：字大，撑满了
])
def test_half_a_neighbour_line_is_not_reported(lines, want):
    window = dataclasses.replace(EDITOR, rect=(0, 0, 300, 100))
    pipe = make([FakeBackend()], Selection(DENY, []), lambda: None, Emitter(lambda e: None), fake_win([window]))
    reg = Region(1, np.zeros((60, 200, 3), np.uint8), 50, 20, [window], None, time.time(), still=True)

    class OCR:
        def read(self, pixels):
            return [Line(text, 20, top, 150, bottom, 0.95) for text, top, bottom in lines]

    assert [e.text for e in pipe._hold_updates(pipe._read_lines(OCR(), reg), reg)] == want


LINE = "Remember to save your progress"
WIDE = (100, 40, 400, 60)  # 30 个字（含空格），每个 10 像素宽


@pytest.mark.parametrize("old,text,box,cut,want", [
    (LINE, "ber to sa", (150, 40, 250, 60), (True, True), True),  # 背景在动，切出来的一截
    (LINE, "nber to sa", (150, 40, 250, 60), (True, True), True),  # 切口上的字认错了
    (LINE, "progress", (320, 40, 400, 60), (True, False), True),
    (LINE, "ber to have your pr", (150, 40, 340, 60), (True, True), False),  # 只改了一个字母
    ("return result - discount", "rn result * disc", (140, 40, 300, 60), (True, True), False),  # 只改了一个符号
    (LINE, "ed to lo", (150, 40, 250, 60), (True, True), False),  # 那里换了字
    (LINE, "Remember to save your progress", WIDE, (False, False), False),  # 整行重新出现
    (LINE, "progress no", (320, 40, 430, 60), (True, False), False),  # 接着打字
    (LINE, "progres", (320, 40, 388, 60), (True, False), False),  # 删了字
    (LINE, "progress", (320, 80, 400, 100), (True, False), False),  # 另一行
    (LINE, "Remember", (300, 40, 380, 60), (True, True), False),  # 同样的字，不是那个位置
    ("好的，明天见", "天", (190, 40, 210, 60), (True, True), True),
    ("好的，明天见", "不", (190, 40, 210, 60), (True, True), False),
    ("Room 12 is open", "om 13 is", (130, 40, 230, 60), (True, True), False),  # 数字不能差
])
def test_scraps_of_a_line_already_reported(old, text, box, cut, want):
    t = Typed()
    t.remember(old, (100, 40, 100 + (120 if old[0] == "好" else 10 * len(old)), 60))
    assert t.repeats(text, box, cut) is want


def test_scraps_of_two_rows_read_as_one():
    t = Typed()
    t.remember("The night market opens again", (100, 40, 380, 60))
    t.remember("Backups are created every Sunday", (100, 70, 420, 90))
    assert t.repeats("market opens ups are crea", (200, 40, 330, 90), (True, True))
    assert not t.repeats("market closed no more tea", (200, 40, 330, 90), (True, True))


def test_words_changed_and_changed_back():
    t = Typed()
    t.remember("The harbor door is open now", (100, 40, 370, 60))
    spot = (290, 40, 330, 60)
    assert not t.repeats("shut", spot, (True, True))
    t.remember("shut", spot)
    assert not t.repeats("open", spot, (True, True))


def test_one_character_changed_and_changed_back():
    t = Typed()
    t.remember("return result - discount", (100, 40, 340, 60))
    spot = (140, 40, 300, 60)
    assert not t.repeats("rn result * disc", spot, (True, True))
    t.remember("rn result * disc", spot)
    assert not t.repeats("rn result - disc", spot, (True, True))


@pytest.mark.parametrize("part,want", [("ber to sa", []), ("ed to loa", ["ed to loa"])])
def test_pipeline_drops_scraps_when_only_the_background_moved(part, want):
    out = []
    window = dataclasses.replace(EDITOR, rect=(0, 0, 500, 100))

    class OCR:
        def read(self, pixels):
            return [Line(part, 0, 10, 100, 30, 0.95)]

    pipe = make([FakeBackend()], Selection(DENY, []), OCR, Emitter(out.append), fake_win([window]))
    pipe.monitor = {"left": 0, "top": 0, "width": 500, "height": 100}
    pipe.screens = [(1, pipe.monitor)]
    pipe.typed.remember(LINE, WIDE)
    pipe.regions.put(Region(1, np.zeros((45, 100, 3), np.uint8), 150, 30, [window], None, time.time(), still=True))
    threading.Timer(0.4, pipe._stop.set).start()
    pipe._ocr_loop(OCR())
    assert [e["text"] for e in out if e["type"] == "text"] == want


OLD, OLD_BOX, SHORT_BOX = "要删除全部旧照片吗", (100, 40, 300, 60), (100, 40, 167, 60)


def screen(*ink, background=255):
    """一块画面：ink 里每个 (左, 右) 画几条竖线，当作字。返回 grab。"""
    p = np.full((100, 500, 3), background, np.uint8)
    for left, right in ink:
        p[45:56, left:right:4] = 0
    return lambda box: p[box[1]:box[3], box[0]:box[2]]


def test_line_that_got_shorter():
    t = Typed()
    t.remember(OLD, OLD_BOX)
    assert not t.changed("要删除", SHORT_BOX, True, 0)  # 没有画面，看不出来
    assert not t.changed("要删除", SHORT_BOX, True, 0, screen((102, 298)))  # 后面的字还在，是 OCR 只读到半行
    assert not t.changed("要删除", SHORT_BOX, True, 0, screen((102, 165), (280, 298)))  # 还剩一两个字
    assert t.changed("要删除", SHORT_BOX, True, 0, screen((102, 165), (169, 171)))  # 真的空了，旁边是光标
    t.remember("要删除", SHORT_BOX)
    assert not t.changed("要删除", SHORT_BOX, True, 1, screen((102, 165)))  # 只报一次
    assert t.changed(OLD, OLD_BOX, True, 2, screen((102, 298)))  # 又写回来了


def test_shorter_line_on_other_backgrounds_and_in_the_middle():
    gradient = np.linspace(255, 180, 500).astype(np.uint8)[None, :, None]
    t = Typed()
    t.remember(OLD, OLD_BOX)
    assert t.changed("删除全部", (150, 40, 250, 60), True, 0, screen((152, 248), background=gradient))  # 居中的字，两头都空了
    t = Typed()
    t.remember(OLD, OLD_BOX)
    noise = np.random.default_rng(1).integers(0, 255, (100, 500, 3), np.uint8)
    assert not t.changed("要删除", SHORT_BOX, True, 0, screen((102, 165), background=noise))  # 照片上看不准，不报


def test_only_a_mark_or_caret_went_away():
    t = Typed()
    t.remember("明天下午开会。", (100, 40, 240, 60))
    assert not t.changed("明天下午开会", (100, 40, 220, 60), True, 0, screen((102, 218)))
    t.remember("明天下午开会l", (100, 40, 240, 60))
    assert not t.changed("明天下午开会", (100, 40, 220, 60), True, 0, screen((102, 218)))


def test_shorter_line_still_never_gives_away_codes():
    t = Typed()
    t.remember("A7K9Q2 是你的取件码", (100, 40, 300, 60))
    if mask.masking():
        assert not t.changed("A7K9Q2", SHORT_BOX, True, 0, screen((102, 165)))
