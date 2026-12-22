"""管线（截屏/分析/识别三个线程）的测试：用假的后端、假的窗口、假的 OCR。
不需要 Windows，也不需要屏幕。

运行：python -m tests.test_pipeline
"""

import threading
import time

import numpy as np

from glance.backends import Frame
from glance.change import ChangeTracker
from glance.events import Emitter, LifecycleEvent, StatsEvent
from glance.eventlayer import EventLayer
from glance.layout import Line
from glance.pipeline import DropOldestQueue, LatestSlot, Pipeline, RateControl, Region, WinApi
from glance.selection import ALLOW, DENY, Selection
from glance.windows import Window, app_at

MONITOR = {"left": 0, "top": 0, "width": 200, "height": 100}
SCREENS = [(1, MONITOR)]
SECRET = Window("聊天", "chat.exe", (100, 0, 200, 100), hwnd=2)
EDITOR = Window("记事本", "notepad.exe", (0, 0, 100, 100), hwnd=1)


class FakeBackend:
    """每次都给一张全白的画面。"""

    name = "fake"
    signals_change = False

    def __init__(self):
        self.started = self.stopped = False

    def start(self):
        self.started = True

    def latest(self):
        return Frame(np.full((100, 200, 3), 255, dtype=np.uint8), time.monotonic())

    def stop(self):
        self.stopped = True


class FakeOCR:
    """不管给什么图，都「认出」同一行字；把收到的图记下来。"""

    def __init__(self):
        self.seen: list[np.ndarray] = []

    def read(self, img):
        self.seen.append(img)
        return [Line("Hello world", 10, 10, 60, 20, score=0.9)]


def fake_win(windows, fg=1, rects=None, overlays=()):
    """rects：hwnd -> 窗口「现在」的位置（模拟窗口在两次列表刷新之间被拖动）。
    overlays：Alt+Tab 等预览界面的范围。"""
    rects = rects or {}
    return WinApi(lambda: list(windows), lambda: fg, app_at, lambda hwnd: rects.get(hwnd), lambda: list(overlays))


def make(sources, sel, make_ocr, emit, win, **kw):
    kw.setdefault("rate", RateControl(fixed=0.01))
    return Pipeline(sel, sources, MONITOR, SCREENS, make_ocr, emit, win=win, **kw)


def run_pipeline(sel, windows, seconds=0.5, overlays=(), **kw):
    events = []
    ocrs = []

    def make_ocr():
        ocrs.append(FakeOCR())
        return ocrs[-1]

    backend = FakeBackend()
    pipe = make([backend], sel, make_ocr, Emitter(events.append), fake_win(windows, overlays=overlays), **kw)
    pipe.start()
    time.sleep(seconds)
    pipe.stop()
    pipe.check()
    return events, ocrs, backend, pipe


def test_text_and_focus_events():
    events, ocrs, backend, pipe = run_pipeline(Selection(DENY, []), [EDITOR])
    assert backend.started and backend.stopped
    types = [e["type"] for e in events]
    assert types.count("focus") == 1, types
    # 画面一直不变，第一帧识别一次；同一行字 60 秒内只报告一次
    texts = [e for e in events if e["type"] == "text"]
    assert len(texts) == 1, texts
    t = texts[0]
    assert t["text"] == "Hello world" and t["bbox"] == [10, 10, 50, 10] and t["app"] == "notepad.exe"
    assert t["region"] == "top_left" and t["screen"] == 1 and t["confidence"] == 0.9
    assert t["source"] == "core:ocr" and t["location"]["bbox"] == t["bbox"]
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))


def test_focus_on_window_not_listed_yet():
    """新窗口刚成为前台时还不在窗口列表里：等它出现后照样发 focus（以前会永远漏掉）。"""
    calls = {"n": 0}

    def windows():
        calls["n"] += 1
        return [EDITOR] if calls["n"] > 3 else []

    events = []
    win = WinApi(windows, lambda: 1, app_at, lambda hwnd: None, lambda: [])
    pipe = make([FakeBackend()], Selection(DENY, []), FakeOCR, Emitter(events.append), win)
    pipe.start()
    time.sleep(0.5)
    pipe.stop()
    pipe.check()
    focus = [e for e in events if e["type"] == "focus"]
    assert len(focus) == 1 and focus[0]["app"] == "notepad.exe", focus


def test_event_ts_is_capture_time():
    """text 事件的 ts 是截到那一帧的时刻，不是 OCR 做完的时刻。"""

    class SlowOCR(FakeOCR):
        def read(self, img):
            time.sleep(0.3)
            return super().read(img)

    events = []
    before = time.time()
    pipe = make([FakeBackend()], Selection(DENY, []), SlowOCR, Emitter(events.append), fake_win([EDITOR]))
    pipe.start()
    time.sleep(0.6)
    pipe.stop()
    pipe.check()
    text = next(e for e in events if e["type"] == "text")
    first_frame_by = before + 0.2  # 第一帧在启动后很快就截到
    assert before - 0.05 <= text["ts"] < first_frame_by, (text["ts"] - before)


def test_denied_window_blacked_out_before_ocr():
    events, ocrs, _, _ = run_pipeline(Selection(DENY, ["chat.exe"]), [SECRET, EDITOR])
    img = ocrs[0].seen[0]  # 第一帧整屏都交给 OCR
    assert img.shape == (100, 200, 3)
    assert (img[:, 100:] == 0).all(), "屏蔽的窗口必须是黑的"
    assert (img[:, :100] == 255).all()
    focus = [e for e in events if e["type"] == "focus"][0]
    assert focus["app"] == "notepad.exe" and focus["title"] == "记事本"


def test_grab_returns_blacked_copy():
    _, _, _, pipe = run_pipeline(Selection(DENY, ["chat.exe"]), [SECRET, EDITOR], seconds=0.3)
    whole = pipe.grab()
    assert whole.shape == (100, 200, 3) and (whole[:, 100:] == 0).all(), "插件拿到的画面也必须已经涂黑"
    part = pipe.grab(bbox=[90, 10, 20, 5])
    assert part.shape == (5, 20, 3) and (part[:, :10] == 255).all() and (part[:, 10:] == 0).all()
    part[:] = 7  # 改拷贝不影响原帧
    assert (pipe.grab(bbox=[90, 10, 20, 5])[:, :10] == 255).all()
    assert pipe.grab(window_at=(50, 50)).shape == (100, 100, 3)  # 记事本窗口
    assert pipe.grab(screen=1).shape == (100, 200, 3)
    assert pipe.grab(screen=9) is None
    assert pipe.grab(bbox=[500, 500, 10, 10]) is None  # 不在画面里


def test_frame_change_only_when_asked():
    events, *_ = run_pipeline(Selection(DENY, []), [EDITOR], seconds=0.3)
    assert not [e for e in events if e["type"] == "frame_change"]
    events, *_ = run_pipeline(Selection(DENY, []), [EDITOR], seconds=0.3, frame_changes=True)
    changes = [e for e in events if e["type"] == "frame_change"]
    assert len(changes) == 1, changes  # 第一帧整屏算一次变化，之后画面不变
    c = changes[0]
    assert c["bbox"] == [0, 0, 200, 100] and c["screen"] == 1 and "pixels" not in c


def test_allow_mode_uses_window_grabs():
    class Grabber:
        name = "fakewindows"

        def __init__(self):
            self.grabbed, self.synced = [], []

        def start(self):
            pass

        def sync(self, windows):
            self.synced = [w.app for w in windows]

        def grab(self, w):
            self.grabbed.append(w.app)
            return np.full((100, 100, 3), 7, dtype=np.uint8)

        def stop(self):
            pass

    events, ocrs = [], []
    sel = Selection(ALLOW, ["notepad.exe"])
    grabber = Grabber()
    pipe = make([grabber], sel, lambda: ocrs.append(FakeOCR()) or ocrs[-1], Emitter(events.append),
                fake_win([SECRET, EDITOR], fg=2))
    pipe.start()
    time.sleep(0.3)
    pipe.stop()
    assert set(grabber.grabbed) == {"notepad.exe"} and grabber.synced == ["notepad.exe"]
    img = ocrs[0].seen[0]
    assert (img[:, :100] == 7).all() and (img[:, 100:] == 0).all()
    assert pipe.backend_name == "fakewindows"
    windows = [e for e in events if e["type"] == "window"]
    assert len(windows) == 1 and windows[0]["app"] == "notepad.exe" and windows[0]["moved"] is False
    # 前台是被屏蔽的软件：focus 不带标题
    focus = [e for e in events if e["type"] == "focus"][0]
    assert focus["app"] == "chat.exe" and "title" not in focus


def test_stats():
    _, _, _, pipe = run_pipeline(Selection(DENY, []), [EDITOR], seconds=0.3)
    s = pipe.stats()
    assert isinstance(s, StatsEvent) and s.backend == "fake"
    assert s.fps > 5 and s.capture_ms >= 0 and s.ocr_ms >= 0
    d = s.to_dict()
    for key in ("fps", "dropped_frames", "dropped_regions", "ocr_queue", "capture_ms", "detect_ms", "ocr_ms", "backend"):
        assert key in d, key
    # 第二次只统计这之后的：管线已经停了，没有新帧
    assert pipe.stats().fps == 0


def test_two_ocr_workers():
    events, ocrs, _, _ = run_pipeline(Selection(DENY, []), [EDITOR], ocr_workers=2)
    assert len(ocrs) == 2
    assert len([e for e in events if e["type"] == "text"]) == 1


def test_thread_error_reaches_main_thread():
    class Broken(FakeBackend):
        def latest(self):
            raise RuntimeError("截屏坏了")

    pipe = make([Broken()], Selection(DENY, []), FakeOCR, lambda e: None, fake_win([EDITOR]))
    pipe.start()
    time.sleep(0.2)
    pipe.stop()
    try:
        pipe.check()
    except RuntimeError as e:
        assert "截屏坏了" in str(e)
    else:
        raise AssertionError("应该抛出截屏线程里的错误")


def test_falls_back_to_next_source():
    class NoStart(FakeBackend):
        name = "broken"

        def start(self):
            raise OSError("这台电脑不支持")

    events = []
    pipe = make([NoStart(), FakeBackend()], Selection(DENY, []), FakeOCR, Emitter(events.append), fake_win([EDITOR]))
    pipe.start(lambda: events.append("ready"))
    time.sleep(0.2)
    pipe.stop()
    pipe.check()
    assert pipe.backend_name == "fake" and "不支持" in pipe.failed[0]
    assert events[0] == "ready", "start 事件要在其他事件之前"
    assert any(isinstance(e, dict) and e["type"] == "text" for e in events)


def test_dragged_hidden_window_stays_black():
    """窗口列表还没刷新，但屏蔽的窗口已经被拖走了：要按它现在的位置涂黑。"""
    frames = []

    class Spy(ChangeTracker):
        def update(self, frame, now, dirty=None):
            frames.append(frame.copy())
            return super().update(frame, now, dirty)

    moved = {2: (0, 0, 100, 100)}  # 聊天窗口其实已经被拖到了左半边
    pipe = make([FakeBackend()], Selection(DENY, ["chat.exe"]), FakeOCR, lambda e: None,
                fake_win([SECRET, EDITOR], rects=moved), tracker=Spy())
    pipe.start()
    time.sleep(0.15)  # 比窗口列表刷新间隔（0.2 秒）短
    pipe.stop()
    assert len(frames) > 3
    # 第一帧刚列出窗口，用的是列表里的位置（右半边）
    assert (frames[0][:, 100:] == 0).all()
    # 之后的帧：列表没刷新，但每帧都重新查了屏蔽窗口的位置
    assert all((f[:, :100] == 0).all() for f in frames[1:])


class FakeGrabber:
    """截单个窗口：整块填成 120；img=None 模拟截不到。"""

    def __init__(self, works=True):
        self.works, self.stopped = works, False

    def start(self): ...

    def sync(self, windows):
        self.windows = windows

    def grab(self, w):
        l, t, r, b = w.rect
        return np.full((b - t, r - l, 3), 120, dtype=np.uint8) if self.works else None

    def stop(self):
        self.stopped = True


def test_sees_through_hidden_overlay():
    """屏蔽的聊天软件用透明浮层盖住全屏：看到的是下面窗口自己的画面，别的屏蔽窗口仍然是黑的。"""
    layer = Window("浮层", "chat.exe", (0, 0, 200, 100), layered=True, hwnd=5)
    pinned = Window("小窗", "chat.exe", (60, 40, 90, 70), hwnd=6)
    grabber = FakeGrabber()
    events, ocrs, _, pipe = run_pipeline(Selection(DENY, ["chat.exe"]), [pinned, layer, EDITOR], overlay_grabbers=[grabber])
    img = pipe._latest.pixels
    assert (img[:40, :100] == 120).all()  # 窗口自己的画面，不是屏幕上的（255）
    assert (img[40:70, 60:90] == 0).all()  # 置顶的聊天小窗
    assert (img[:, 100:] == 0).all()  # 浮层盖着、但不在前台窗口里的地方
    assert grabber.windows == [EDITOR] and grabber.stopped
    texts = [e for e in events if e["type"] == "text"]
    assert texts and texts[0]["app"] == "notepad.exe"  # 不记到聊天软件头上


def test_overlay_stays_black_when_window_cannot_be_grabbed():
    layer = Window("浮层", "chat.exe", (0, 0, 200, 100), layered=True, hwnd=5)
    for grabbers in ([FakeGrabber(works=False)], [], None):
        _, _, _, pipe = run_pipeline(Selection(DENY, ["chat.exe"]), [layer, EDITOR], seconds=0.15, overlay_grabbers=grabbers)
        assert not pipe._latest.pixels.any()


def test_alt_tab_blacked_out_when_something_is_hidden():
    alt_tab = [(20, 20, 80, 60)]
    _, ocrs, _, _ = run_pipeline(Selection(DENY, ["chat.exe"]), [EDITOR], overlays=alt_tab)
    img = ocrs[0].seen[0]
    assert (img[20:60, 20:80] == 0).all() and (img[0:20, 0:100] == 255).all()
    # 什么都没屏蔽时不用涂
    _, ocrs, _, _ = run_pipeline(Selection(DENY, []), [EDITOR], overlays=alt_tab)
    assert (ocrs[0].seen[0][:, :100] == 255).all()


def test_rate_control():
    r = RateControl(idle_fps=2, max_fps=60)
    assert r.fps(100.0) == 2  # 从来没变过：空闲帧率
    r.note_change(100.0)
    assert r.fps(100.5) == 60  # 刚变过：最高
    assert 2 < r.fps(101.6) < 60  # 静止超过 1 秒：慢慢降
    assert r.fps(110.0) == 2  # 很久没变：回到空闲
    assert r.poll_interval() == 1 / 60
    fixed = RateControl(fixed=0.5)
    fixed.note_change(0.0)
    assert fixed.interval(0.1) == 0.5 and fixed.poll_interval() == 0.5


def test_latest_slot_keeps_only_newest():
    slot = LatestSlot()
    for i in range(5):
        slot.put(i)
    assert slot.take(0.01) == 4 and slot.dropped == 4
    assert slot.take(0.01) is None


def test_queue_drops_oldest():
    q = DropOldestQueue(3)
    for i in range(5):
        q.put(i)
    assert q.dropped == 2 and len(q) == 3
    assert [q.get(0.01) for _ in range(4)] == [2, 3, 4, None]


def test_emitter_seq_in_order_across_threads():
    got = []
    emit = Emitter(got.append)

    def worker():
        for _ in range(500):
            emit(LifecycleEvent(state="x"))

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert [e["seq"] for e in got] == list(range(1, 2001))


def test_same_region_not_read_twice():
    """一模一样的区域再出现时，用上次的识别结果，不再做 OCR；发出的事件和以前一样（事件层：60 秒内同一行字只报一次）。"""
    events = []
    ocr = FakeOCR()
    sel = Selection(DENY, [])
    pipe = make([FakeBackend()], sel, lambda: ocr, Emitter(events.append, EventLayer()), fake_win([EDITOR]))
    img = np.full((40, 80, 3), 200, np.uint8)
    other = img.copy()
    other[0, 0] = 0
    for pixels in (img, img.copy(), other):
        pipe.regions.put(Region(1, pixels, 0, 0, [EDITOR], sel.keeps, time.time()))
    t = threading.Thread(target=pipe._ocr_loop, args=(ocr,), daemon=True)
    t.start()
    time.sleep(0.4)
    pipe._stop.set()
    t.join(1)
    assert len(ocr.seen) == 2, "第二块和第一块一模一样，不应该再识别"
    assert pipe.stats().ocr_reused == 1
    assert [e["text"] for e in events if e["type"] == "text"] == ["Hello world"]


def test_full_ocr_off():
    events, ocrs, _, pipe = run_pipeline(Selection(DENY, []), [EDITOR], full_ocr=False)
    assert ocrs == [] and not [e for e in events if e["type"] == "text"]
    assert [e for e in events if e["type"] == "focus"], "别的事件照常"
    stats = pipe.stats()
    assert stats.ocr_reused is None and stats.ocr_queue == 0



def test_title_change_in_same_window():
    """没换窗口、标题变了（记事本存盘后）：稳住后再发一个 retitled 的 focus；一直在变的标题不报。"""
    import dataclasses

    from glance import pipeline

    def run(titles):
        calls = {"n": 0}

        def windows():
            calls["n"] += 1
            return [dataclasses.replace(EDITOR, title=titles(calls["n"]))]

        events = []
        win = WinApi(windows, lambda: 1, app_at, lambda hwnd: None, lambda: [])
        pipe = make([FakeBackend()], Selection(DENY, []), FakeOCR, Emitter(events.append), win)
        pipe.start()
        time.sleep(1.0)
        pipe.stop()
        pipe.check()
        return [e for e in events if e["type"] == "focus"]

    old = pipeline.TITLE_SETTLE
    pipeline.TITLE_SETTLE = 0.3
    try:
        focus = run(lambda n: "*无标题 - 记事本" if n < 3 else "hello.txt - 记事本")
        assert [f.get("retitled") for f in focus] == [None, True], focus
        assert focus[1]["title"] == "hello.txt - 记事本" and focus[1]["app"] == "notepad.exe"
        assert "hello.txt" in focus[1]["text"]
        focus = run(lambda n: f"进度 {n}%")  # 每次刷新都不一样
        assert len(focus) == 1, focus
    finally:
        pipeline.TITLE_SETTLE = old


def test_closed_window_reported_with_next_focus():
    """前台窗口不在窗口列表里了 = 关掉了：下一个 focus 带 closed；被屏蔽的软件不报标题。"""
    import dataclasses

    calc = dataclasses.replace(EDITOR, title="计算器", app="calculatorapp.exe", hwnd=2)
    secret = dataclasses.replace(EDITOR, title="秘密", app="chat.exe", hwnd=3)

    def run(sel, first):
        calls = {"n": 0}

        def windows():
            calls["n"] += 1
            return [first, EDITOR] if calls["n"] < 4 else [EDITOR]

        def fg():
            return first.hwnd if calls["n"] < 4 else EDITOR.hwnd

        events = []
        win = WinApi(windows, fg, app_at, lambda hwnd: None, lambda: [])
        pipe = make([FakeBackend()], sel, FakeOCR, Emitter(events.append), win)
        pipe.start()
        time.sleep(1.0)
        pipe.stop()
        pipe.check()
        return [e for e in events if e["type"] == "focus"]

    from glance import pipeline
    old = pipeline.WINDOW_REFRESH
    pipeline.WINDOW_REFRESH = 0.05
    try:
        focus = run(Selection(DENY, []), calc)
        assert [f["app"] for f in focus] == ["calculatorapp.exe", "notepad.exe"], focus
        assert "closed" not in focus[0] and focus[1]["closed"] == "calculatorapp.exe — 计算器", focus
        assert focus[1]["text"].startswith("关掉了 calculatorapp.exe — 计算器") or focus[1]["text"].startswith("Closed"), focus
        focus = run(Selection(DENY, ["chat.exe"]), secret)
        assert focus[1]["closed"] == "chat.exe", focus
    finally:
        pipeline.WINDOW_REFRESH = old

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
