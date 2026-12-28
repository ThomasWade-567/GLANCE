"""一行字里只有数字变了（figures.Updates）：停住后报完整的一行，不刷屏，也不漏验证码。"""

import dataclasses
import time

import numpy as np
import pytest

from glance import mask
from glance.events import Emitter
from glance.figures import EVERY_S, QUIET_S, Updates
from glance.layout import Line
from glance.mask import HIDDEN
from glance.pipeline import Captured, Region
from glance.selection import DENY, Selection
from tests.test_pipeline import EDITOR, FakeBackend, fake_win, make

BOX = (10, 40, 90, 60)
STILL = np.zeros((20, 80, 3), np.uint8)


def due(u, now, pixels=STILL):
    return u.due(now, lambda box: pixels, lambda box: None)


def settle(u, now):
    """now 时放进去的，停住以后取出来。"""
    assert due(u, now) == [] and due(u, now + QUIET_S - 0.1) == []
    return due(u, now + QUIET_S)


def test_waits_until_the_number_stops():
    u = Updates()
    u.remember("已处理 1000 个", BOX)
    assert u.hold("理 1083", (30, 40, 90, 60), True, False, True, 5.0)
    for i in range(20):  # 秒表、帧率：一直在变，一直不取出来
        assert due(u, i * 1.0, np.full_like(STILL, i % 2 * 255)) == []
    assert [p.since for p in due(u, 19.0 + QUIET_S, np.full_like(STILL, 255))] == [5.0]
    assert u.changed("已处理 1083 个", BOX, True, 30.0)
    assert not u.changed("已处理 1083 个", BOX, True, 31.0)


def test_not_taken_while_resting():
    u = Updates()
    u.remember("已处理 1000 个", BOX)
    u.hold("1083", BOX, False, False, True, 0.0)
    for i in range(5):  # 歇着的时候也记着它停了多久
        assert u.due(float(i), lambda box: STILL, lambda box: None, take=False) == []
    assert len(due(u, 4.1)) == 1


def test_same_place_at_most_once_every_while():
    u = Updates()
    u.remember("温度 50 度", BOX)
    u.hold("51", BOX, False, False, True, 0.0)
    assert settle(u, 0.0) and u.changed("温度 51 度", BOX, True, 2.0)
    u.hold("52", BOX, False, False, True, 0.0)
    assert settle(u, 10.0) == []
    assert due(u, 2.0 + EVERY_S) and u.changed("温度 53 度", BOX, True, 2.0 + EVERY_S)


@pytest.mark.parametrize("old, new, want", [
    ("已处理 1000 个", "已处理 1083 个", True),
    ("下载 45% 完成", "下载 60% 完成", True),
    ("北京时间 14:35 星期五", "北京时间 14:36 星期五", False),
    ("小明 3 分钟前", "小明 4 分钟前", False),
    ("Bob 59 minutes ago", "Bob 1 hour ago", False),
    ("已处理：1000 个", "已处理: 1000个", False),  # 只是标点、空格读得不一样
    ("总数 100000 个", "总数 100083 个", True),
    ("MyBank 482913 refresh", "MyBank 771205 refresh", False),  # 换掉了的 6 位数字像验证码
    ("MyBank 482 913 refresh", "MyBank 771 205 refresh", False),
    ("更新于 2026-12-24", "更新于 2026-12-25", True),
    ("验证码 " + HIDDEN, "验证码 " + HIDDEN, False),
    ("", "MyBank 771205 refresh", False),
])
def test_what_is_reported(old, new, want):
    u = Updates()
    if old:
        u.remember(old, BOX)
    assert u.changed(new, BOX, True, 0.0) == want


def test_a_dropped_number_is_still_the_new_start():
    u = Updates()
    u.remember("总数 100000 个", BOX)
    assert not u.changed("总数 200000 个", BOX, True, 0.0) and u.changed("总数 200083 个", BOX, True, 1.0)


def test_only_number_changes_are_held():
    u = Updates()
    assert not u.hold("您有 3 条新消息", BOX, False, True, True, 0.0)  # 第一次出现，又是完整的：照常马上报
    u.remember("您有 3 条新消息", BOX)
    assert not u.hold("下载 5 个文件", BOX, False, True, True, 0.0)  # 换成了别的话
    assert u.hold("您有 4 条新消息", BOX, False, True, True, 0.0)
    assert not u.hold("您有 4 条新消息", BOX, False, True, False, 0.0)  # 一大片都变了：列表在滚动
    assert not u.hold("您有新消息", BOX, True, True, True, 0.0)
    assert not u.hold("1083", (10, 200, 90, 220), False, False, True, 0.0)  # 单独的数字，那里原来也没有字


def test_place_where_nothing_was_read():
    u = Updates()
    u.hold_place(BOX, 0.0)
    assert settle(u, 0.0) == []  # 那里原来没有带数字的一行
    u.remember("您有 3 条新消息", BOX)
    u.hold_place(BOX, 0.0)
    assert len(settle(u, 10.0)) == 1


class RowOCR:
    """屏幕上只有一行字：画面够宽时读到整行，窄的只读到中间一截。"""

    def __init__(self):
        self.full, self.part = "", ""

    def read(self, img):
        if img.shape[1] > 150:
            return [Line(self.full, 10, img.shape[0] // 2 - 10, 190, img.shape[0] // 2 + 10, score=0.99)]
        return [Line(self.part, 0, 10, img.shape[1], 30, score=0.99)]


def run_change(first, part, then):
    """先读到整行 first，然后中间一小块变了，那一小块读到 part，整行其实是 then。返回报出来的字。"""
    mask._known.clear()
    events, ocr = [], RowOCR()
    window = dataclasses.replace(EDITOR, rect=(0, 0, 200, 100))
    pipe = make([FakeBackend()], Selection(DENY, []), lambda: ocr, Emitter(events.append), fake_win([window]))
    frame = np.zeros((100, 200, 3), np.uint8)
    pipe._latest = Captured(1, frame, 0.0, [window], None, wall=time.time())
    ocr.full, ocr.part = first, part

    def emit(ready):
        for e in ready:
            box = (e.bbox[0], e.bbox[1], e.bbox[0] + e.bbox[2], e.bbox[1] + e.bbox[3])
            pipe.updates.remember(e.text, box)
            pipe.masked.note(e.text, box)
            pipe._emit_text(e)

    emit(pipe._read_region(ocr, Region(1, frame.copy(), 0, 0, [window], None, time.time(), still=True, frame_w=200)))
    ocr.full = then
    frame[:] = 1
    small = frame[30:70, 80:140].copy()
    emit(pipe._read_region(ocr, Region(2, small, 80, 30, [window], None, time.time(), still=True, frame_w=200)))
    before = len(events)
    for _ in range(2):
        for e in pipe._read_updates(ocr, pipe._latest):
            pipe._emit_text(e)
        for p in pipe.updates._waiting:
            p.still -= QUIET_S
    return [e["text"] for e in events], before


def test_pipeline_reports_the_whole_line():
    texts, before = run_change("已处理 1000 个文件", "理1083个", "已处理 1083 个文件")
    assert before == 1 and texts == ["已处理 1000 个文件", "已处理 1083 个文件"]


def test_pipeline_does_not_leak_a_new_code():
    """以前：新验证码单独一小块被读到，看不到「验证码」三个字，就没遮。"""
    texts, _ = run_change("您的验证码是 482913 请勿泄露", "593021 请勿", "您的验证码是 593021 请勿泄露")
    assert texts == [f"您的验证码是 {HIDDEN} 请勿泄露"]


def test_calculator_results_are_not_held():
    """「sqr( 7744 )」那一行后来变成结果：不能等，也不能受 30 秒一次的限制。"""
    texts, _ = run_change("sqr( 7744 )", "= 59,969,536", "= 59,969,536")
    assert texts == ["sqr( 7744 )", "= 59,969,536"]  # 别的软件里：停住后重读
    window, got = dataclasses.replace(EDITOR, app="calculatorapp.exe", rect=(0, 0, 200, 100)), []
    ocr = RowOCR()
    ocr.part = "= 59,969,536"
    pipe = make([FakeBackend()], Selection(DENY, []), lambda: ocr, got.append, fake_win([window]))
    pipe.updates.remember("sqr( 7744 )", (0, 40, 200, 60))
    ready = pipe._read_region(ocr, Region(1, np.zeros((40, 60, 3), np.uint8), 80, 30, [window], None, time.time(), still=True, frame_w=200))
    assert [e.text for e in ready] == ["= 59,969,536"] and not pipe.updates._waiting
