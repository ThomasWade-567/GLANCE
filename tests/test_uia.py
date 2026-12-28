"""UIA 读取的测试：配置、读不读的判断、遍历上限、去重、可见区域，以及管线里的 UIA 线程（用假的读取器）。
不需要 Windows。

运行：python -m tests.test_uia
"""

import threading
import time
from contextlib import nullcontext

import numpy as np

from glance import uia
from glance.events import Emitter, UiaEvent
from glance.selection import ALLOW, DENY, Selection, visible_parts
from glance.windows import Window
from glance.textout import TextOutput
from tests.test_pipeline import EDITOR, SECRET, FakeBackend, FakeOCR, fake_win, make

VISIBLE = [(0, 0, 100, 100)]


def test_settings():
    s = uia.settings({})
    assert not s.enabled and not s.replace_ocr and (s.max_depth, s.max_nodes, s.max_ms) == (12, 500, 150)
    s = uia.settings({"uia": {"enabled": True, "replace_ocr": True, "max_ms": 80}})
    assert s.enabled and s.replace_ocr and s.max_ms == 80
    for bad in ({"uia": True}, {"uia": {"enabled": 1}}, {"uia": {"max_nodes": 0}}, {"uia": {"max_depth": True}}):
        try:
            uia.settings(bad)
        except ValueError:
            continue
        raise AssertionError(bad)


def test_role_name():
    assert uia.role_name("ButtonControl") == "button"
    assert uia.role_name("ListItemControl") == "list_item"
    assert uia.role_name("HyperlinkControl") == "hyperlink"
    assert uia.role_name("") == "unknown"


def test_judge():
    rect = (10, 10, 30, 20)
    assert uia.judge("button", False, False, rect, VISIBLE) == (True, True)
    assert uia.judge("edit", False, True, rect, VISIBLE) == (False, False)  # 密码框：不读、也不往里看
    assert uia.judge("pane", True, False, rect, VISIBLE) == (False, False)  # 不在屏幕上
    assert uia.judge("scroll_bar", False, False, rect, VISIBLE) == (False, False)
    # 中心点被挡住：自己不读，里面露出来的控件还要看
    assert uia.judge("pane", False, False, rect, [(50, 0, 100, 100)]) == (False, True)
    assert uia.judge("text", False, False, (5, 5, 5, 9), VISIBLE) == (False, True)  # 空范围


class Tree:
    """假的控件树：名字 -> 子控件名字列表。"""

    def __init__(self, kids):
        self.kids = kids
        self.read_names = []

    def children(self, el):
        return iter(self.kids.get(el, []))

    def read(self, el):
        self.read_names.append(el)
        return uia.Node("text", el, (0, 0, 10, 10)), True


def test_walk_reads_in_order_without_root():
    t = Tree({"win": ["a", "b"], "a": ["a1", "a2"], "b": ["b1"]})
    nodes, limited = uia.walk("win", t.children, t.read)
    assert [n.name for n in nodes] == ["a", "a1", "a2", "b", "b1"] and not limited


def test_walk_limits():
    deep = {f"n{i}": [f"n{i + 1}"] for i in range(20)}
    nodes, limited = uia.walk("n0", Tree(deep).children, Tree(deep).read, max_depth=3)
    assert [n.name for n in nodes] == ["n1", "n2", "n3"] and limited
    wide = {"win": [f"c{i}" for i in range(50)]}
    t = Tree(wide)
    nodes, limited = uia.walk("win", t.children, t.read, max_nodes=10)
    assert len(nodes) == 10 and limited
    clock = iter(range(100)).__next__  # 每看一次时间过去 1 秒
    t = Tree(wide)
    nodes, limited = uia.walk("win", t.children, t.read, max_s=3.5, clock=clock)
    assert len(nodes) == 3 and limited


def test_walk_does_not_open_skipped_controls():
    t = Tree({"win": ["pw", "ok"], "pw": ["secret"]})
    t.read = lambda el: (None, False) if el == "pw" else (uia.Node("button", el, (0, 0, 1, 1)), True)
    nodes, _ = uia.walk("win", t.children, t.read)
    assert [n.name for n in nodes] == ["ok"]


def test_clip_text_drops_direction_marks():
    assert uia.clip_text("\u200e2026/12/19\u200f ") == "2026/12/19"
    assert uia.clip_text("x" * 600) == "x" * uia.MAX_TEXT + "…"


def test_tracker_reports_only_new_or_changed():
    tr = uia.Tracker()
    a, b = uia.Node("button", "保存", (0, 0, 1, 1)), uia.Node("edit", "正文", (0, 0, 1, 1), "hello")
    assert tr.diff(1, [a, b]) == [a, b]
    moved = uia.Node("button", "保存", (50, 50, 51, 51))
    assert tr.diff(1, [moved, b]) == []  # 窗口拖动：位置变了不算变
    b2 = uia.Node("edit", "正文", (0, 0, 1, 1), "hello world")
    assert tr.diff(1, [a, b2]) == [b2]
    assert tr.diff(2, [a]) == [a]  # 别的窗口单独记
    assert tr.diff(1, [a, b2]) == []  # 切回来：没变的不重复报
    assert tr.diff(1, [a, a]) == []
    assert tr.diff(3, [a, uia.Node("group", "保存", (0, 0, 1, 1))]) == [a]  # 同一个名字换个种类只报一次


def test_visible_parts():
    top = Window("聊天", "chat.exe", (50, 0, 200, 100), hwnd=2)
    under = Window("记事本", "notepad.exe", (0, 0, 100, 100), hwnd=1)
    parts = visible_parts([top, under], 1)
    # 被挡住的右半边（四边各缩 8 像素圆角）不算
    assert uia.inside(20, 50, parts) and uia.inside(80, 4, parts) and not uia.inside(80, 50, parts), parts
    assert visible_parts([top, under], 2) == [(50, 0, 200, 100)]
    assert visible_parts([top], 9) == []


def test_event_text_and_console():
    e = UiaEvent(app="notepad.exe", role="edit", name="正文", value="hello\nworld", bbox=[0, 0, 10, 10], screen=1,
                 region="top_left").to_dict()
    assert e["source"] == "core:uia" and e["location"]["bbox"] == [0, 0, 10, 10]
    assert e["text"] == "notepad.exe 的输入框：正文: hello\nworld", e["text"]
    lines = []
    out = TextOutput(console=False)
    out._write = lines.append
    out(dict(e, ts=0))
    assert lines == []  # 控制台和文字日志不显示 uia 事件（太多），jsonl 里有


class FakeSource(FakeBackend):
    """两种模式都能用的假截屏：白名单模式要 sync / grab。"""

    def sync(self, windows):
        pass

    def grab(self, w):
        l, t, r, b = w.rect
        return np.full((b - t, r - l, 3), 255, dtype=np.uint8)


class FakeReader:
    """假的 UIA 读取：窗口 1 里有两个控件；记下被读了哪些窗口。"""

    def __init__(self, replace_ocr=False, words="保存"):
        self.s = uia.Settings(enabled=True, replace_ocr=replace_ocr)
        self.reads = []
        self.words = words

    def thread(self):
        return nullcontext()

    def read(self, hwnd, visible):
        self.reads.append((hwnd, visible))
        return [uia.Node("button", self.words, (10, 10, 30, 20))], False


def run(sel, windows, fg, reader, seconds=0.5, **kw):
    events = []
    ocrs = []

    def make_ocr():
        ocrs.append(FakeOCR())
        return ocrs[-1]

    pipe = make([FakeSource()], sel, make_ocr, Emitter(events.append), fake_win(windows, fg=fg), uia=reader, **kw)
    pipe.start()
    time.sleep(seconds)
    stats = pipe.stats()
    pipe.stop()
    pipe.check()
    return events, ocrs, stats


def test_pipeline_reads_foreground_once():
    reader = FakeReader()
    events, _, stats = run(Selection(DENY, ["chat.exe"]), [EDITOR, SECRET], 1, reader)
    got = [e for e in events if e["type"] == "uia"]
    assert len(got) == 1 and got[0]["app"] == "notepad.exe" and got[0]["name"] == "保存", got
    assert got[0]["bbox"] == [10, 10, 20, 10] and got[0]["region"] == "top_left"
    assert reader.reads[0][0] == 1
    assert stats.uia_ms is not None and stats.uia_limits == 0


def test_pipeline_follow_up_read_after_focus():
    reader = FakeReader()
    run(Selection(DENY, []), [EDITOR], 1, reader, seconds=0.8)
    assert len(reader.reads) == 2, reader.reads  # 切到窗口时读一次，0.3 秒后补读一次，之后画面不变就不读


def test_uia_can_be_turned_on_and_off_while_running():
    reader, events = FakeReader(), []
    pipe = make([FakeSource()], Selection(DENY, []), FakeOCR, Emitter(events.append), fake_win([EDITOR], fg=1), uia=reader)
    pipe.uia_on = False
    pipe.start()
    time.sleep(0.4)
    assert not reader.reads and pipe.stats().uia_ms is None
    for n in (1, 2):  # 每次打开都从头读，把现在有的控件都发一遍
        pipe.uia_on = True
        time.sleep(0.5)
        assert len([e for e in events if e["type"] == "uia"]) == n
        pipe.uia_on = False
        time.sleep(0.3)
    pipe.stop()
    pipe.check()


def test_controls_event_says_which_switches_are_still_there():
    class Pages(FakeReader):
        nodes, limited = [uia.Node("check_box", "提醒我", (10, 10, 30, 20), None, "on"), uia.Node("text", "正文", (10, 40, 30, 50))], False

        def read(self, hwnd, visible):
            return list(self.nodes), self.limited

    reader, events = Pages(), []
    pipe = make([FakeSource()], Selection(DENY, []), FakeOCR, Emitter(events.append), fake_win([EDITOR], fg=1), uia=reader)

    def read_again():
        with pipe._uia_lock:
            pipe._uia_boxes.append((10, 10, 50, 50))
        time.sleep(1.2)
        return [[c["name"] for c in e["controls"]] for e in events if e["type"] == "controls"]

    pipe.start()
    time.sleep(0.6)
    assert [e["controls"] for e in events if e["type"] == "controls"] == [[{"name": "提醒我", "state": "on"}]]
    reader.nodes, reader.limited = [uia.Node("toggle", "深色", (10, 10, 30, 20), None, "off")], True
    assert read_again() == [["提醒我"], ["提醒我", "深色"]]  # 没读全：没读到的不算不在了
    reader.limited = False
    assert read_again()[2:] == [["深色"]]
    assert read_again()[3:] == []  # 没变就不再发
    pipe.uia_on = False
    time.sleep(0.4)
    pipe.stop()
    pipe.check()
    assert [e["controls"] for e in events if e["type"] == "controls"][3:] == [[]]


def test_uia_error_does_not_stop_glance():
    class Broken(FakeReader):
        def read(self, hwnd, visible):
            raise OSError("CoInitialize")

    events, _, _ = run(Selection(DENY, []), [EDITOR], 1, Broken(), seconds=0.4)  # run() 里 pipe.check() 不报错
    assert [e for e in events if e["type"] == "text"]


def test_pipeline_never_reads_hidden_apps():
    for sel in (Selection(DENY, ["chat.exe"]), Selection(ALLOW, ["notepad.exe"])):
        reader = FakeReader()
        events, _, _ = run(sel, [SECRET, EDITOR], 2, reader)  # 前台是被屏蔽 / 没选中的聊天软件
        assert reader.reads == [] and not [e for e in events if e["type"] == "uia"]


def test_no_uia_thread_by_default():
    events, _, stats = run(Selection(DENY, []), [EDITOR], 1, None, seconds=0.2)
    assert stats.uia_ms is None and "uia_ms" not in stats.to_dict()
    assert not [t for t in threading.enumerate() if t.name == "uia"]


def test_replace_ocr_skips_window_uia_can_read():
    from glance.pipeline import Captured

    reader = FakeReader(replace_ocr=True, words="x" * uia.ENOUGH_CHARS)
    pipe = make([FakeBackend()], Selection(DENY, []), FakeOCR, Emitter(lambda e: None), fake_win([EDITOR, SECRET], fg=1),
                uia=reader)
    pipe.start()
    time.sleep(0.5)
    assert pipe._uia_cover == 1 and len(reader.reads) == 2  # 记事本读到了足够多的字（补读没变化也不算跟不上）
    # 窗口里画面变了、UIA 却没读到任何变化（Chrome 滚动时会这样）：交回给 OCR
    with pipe._uia_lock:
        pipe._uia_boxes.append((10, 10, 50, 50))
    time.sleep(1.0)
    pipe.stop()
    assert len(reader.reads) == 3 and pipe._uia_cover is None
    pipe._uia_cover = 1
    item = Captured(1, None, 0.0, [EDITOR, SECRET], None)
    assert pipe._uia_covers(item, 10, 10, 50, 50)  # 记事本里的区域：不再 OCR
    assert not pipe._uia_covers(item, 120, 10, 180, 50)  # 别的窗口照常 OCR
    reader = FakeReader(replace_ocr=True, words="短")  # 字太少：照常 OCR
    pipe = make([FakeBackend()], Selection(DENY, []), FakeOCR, Emitter(lambda e: None), fake_win([EDITOR], fg=1), uia=reader)
    pipe.start()
    time.sleep(0.4)
    pipe.stop()
    assert reader.reads and pipe._uia_cover is None



def test_state_text_and_label():
    assert uia.state_text(1, None, True) == "on"
    assert uia.state_text(0, None, False) == "off, disabled"
    assert uia.state_text(2, None, True) == "mixed"
    assert uia.state_text(None, True, True) == "selected"
    assert uia.state_text(None, False, True) == "not selected"
    assert uia.state_text(None, None, False) == "disabled"
    assert uia.state_text(None, None, True) is None
    assert uia.state_label("off, disabled") in ("关，不能点", "off, disabled")


def test_tracker_reports_state_flip():
    tr = uia.Tracker()
    on, off = uia.Node("toggle", "蓝牙", (0, 0, 1, 1), state="on"), uia.Node("toggle", "蓝牙", (0, 0, 1, 1), state="off")
    assert tr.diff(1, [on]) == [on]
    assert tr.diff(1, [on]) == []
    assert tr.diff(1, [off]) == [off]


def test_event_text_has_state():
    e = UiaEvent(app="SystemSettings.exe", role="toggle", name="蓝牙", state="on", bbox=[0, 0, 1, 1], screen=1, region="中")
    assert e.to_dict()["state"] == "on"
    assert e.text in ("SystemSettings.exe 的开关：蓝牙（开）", "toggle in SystemSettings.exe: 蓝牙 (on)"), e.text
    assert "state" not in UiaEvent(app="a", role="button", name="b", bbox=[0, 0, 1, 1], screen=1, region="中").to_dict()

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
