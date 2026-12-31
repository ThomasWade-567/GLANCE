"""几块屏幕：编号、负坐标、跨屏的变化区域、前台窗口拖到另一块屏幕。用假的屏幕和假的截屏库，不需要 Windows。

运行：python -m tests.test_screens
"""

import dataclasses
import sys
import threading
import time
import types

import numpy as np
import pytest

from glance import __main__ as app
from glance import gui, windows
from glance.backends import Frame, dxgi_backend, mss_backend
from glance.events import Emitter, FocusEvent
from glance.layout import Line
from glance.memory import event_text
from glance.pipeline import Pipeline, RateControl, Region, find_screen
from glance.selection import ALLOW, DENY, Selection
from glance.windows import Window
from tests.test_pipeline import EDITOR, fake_win

# 主屏幕 300x200，左边一块 200x100 的副屏，比主屏幕低 50
MAIN = {"left": 0, "top": 0, "width": 300, "height": 200}
SIDE = {"left": -200, "top": 50, "width": 200, "height": 100}
BOTH = {"left": -200, "top": 0, "width": 500, "height": 200}
SCREENS = [(1, MAIN), (2, SIDE)]


def test_find_screen():
    assert find_screen(SCREENS, -1, 60)[0] == 2 and find_screen(SCREENS, 0, 60)[0] == 1
    assert find_screen(SCREENS, -190, 45)[0] == 2  # 两块屏之间的空当：算最近的那块，不是第一块
    assert find_screen(SCREENS, 150, -20)[0] == 1 and find_screen(SCREENS, -500, 60)[0] == 2


class FakeMss:
    """照 Windows 列的顺序给屏幕：这里主屏幕排在后面。"""

    monitors = [BOTH, SIDE, MAIN]

    def __enter__(self):
        return self

    def __exit__(self, *a):
        pass


def test_one_is_always_the_main_screen(monkeypatch):
    monkeypatch.setattr(mss_backend.mss, "mss", FakeMss)
    assert mss_backend.monitors(0) == (BOTH, SCREENS)
    assert mss_backend.monitors(1) == (MAIN, [(1, MAIN)])
    assert mss_backend.monitors(2) == (SIDE, [(2, SIDE)])


# ---- dxgi：两块屏幕接在两块显卡上 ----

class FakeOutput:
    def __init__(self, s):
        self.s = s

    def update_desc(self):
        s = self.s
        box = types.SimpleNamespace(left=s["left"], top=s["top"], right=s["left"] + s["width"], bottom=s["top"] + s["height"])
        self.desc = types.SimpleNamespace(DesktopCoordinates=box)


def fake_dxcam(outputs, frames):
    """outputs：每块显卡接着的屏幕；frames：(显卡, 输出) -> 还没取走的画面。"""
    class Camera:
        def __init__(self, key):
            self.key = key

        def grab(self, new_frame_only=True):
            return frames[self.key].pop(0) if frames[self.key] else None

        def release(self):
            pass

    lib = types.ModuleType("dxcam")
    setattr(lib, "__factory", types.SimpleNamespace(outputs=[[FakeOutput(s) for s in card] for card in outputs]))
    lib.create = lambda device_idx, output_idx, output_color: Camera((device_idx, output_idx))
    return lib


def test_dxgi_puts_every_screen_in_its_place(monkeypatch):
    def paint(s, v):
        return np.full((s["height"], s["width"], 3), v, np.uint8)

    frames = {(0, 0): [paint(SIDE, 7)], (1, 0): [paint(MAIN, 9)]}
    monkeypatch.setattr(mss_backend.mss, "mss", FakeMss)
    monkeypatch.setitem(sys.modules, "dxcam", fake_dxcam([[SIDE], [MAIN]], frames))
    src = dxgi_backend.DxgiBackend(0)
    src.start()
    first = src.latest().pixels
    assert first.shape == (200, 500, 3)
    assert (first[50:150, :200] == 7).all() and (first[:, 200:] == 9).all()
    assert (first[:50, :200] == 0).all() and (first[150:, :200] == 0).all()  # 没有屏幕的地方是黑的
    assert src.latest() is None
    frames[(0, 0)].append(paint(SIDE, 8))
    frame = src.latest()
    assert frame.dirty == [(0, 50, 200, 150)] and (frame.pixels[50:150, :200] == 8).all() and (frame.pixels[:, 200:] == 9).all()


def test_dxgi_unknown_screen_is_refused(monkeypatch):
    monkeypatch.setattr(mss_backend.mss, "mss", FakeMss)
    monkeypatch.setitem(sys.modules, "dxcam", fake_dxcam([[MAIN]], {}))
    with pytest.raises(RuntimeError, match="-200"):  # 有一块对不上（比如 USB 显示器）：退回 mss
        dxgi_backend.DxgiBackend(0)


# ---- 管线 ----

class Still:
    """一张不变的画面，两块屏幕都在里面。"""

    name, signals_change = "still", False

    def start(self): ...

    def latest(self):
        return Frame(np.full((200, 500, 3), 200, np.uint8), time.monotonic())

    def stop(self): ...


class SizeOCR:
    """「读到」的字写着收到的图有多大。"""

    def read(self, img, **_):
        h, w = img.shape[:2]
        return [Line(f"picture {w} by {h}", 10, 10, 90, 25, score=0.99)]


def make(emit, windows=(), screens=SCREENS, **kw):
    kw.setdefault("sel", Selection(DENY, []))
    kw.setdefault("sources", [Still()])
    return Pipeline(kw.pop("sel"), kw.pop("sources"), BOTH, screens, SizeOCR, emit, win=kw.pop("win", None) or fake_win(windows),
                    rate=RateControl(fixed=0.01), **kw)


def test_every_screen_is_read_on_its_own():
    events = []
    side = dataclasses.replace(EDITOR, app="side.exe", rect=(-200, 50, 0, 150))
    main = dataclasses.replace(EDITOR, app="main.exe", rect=(0, 0, 300, 200), hwnd=5)
    pipe = make(Emitter(events.append), [side, main])
    pipe.start()
    end = time.monotonic() + 5
    while time.monotonic() < end and sum(e["type"] == "text" for e in events) < 2:
        time.sleep(0.02)
    pipe.stop()
    pipe.check()
    texts = {e["text"]: e for e in events if e["type"] == "text"}
    assert set(texts) == {"picture 300 by 200", "picture 200 by 100"}
    left = texts["picture 200 by 100"]
    assert left["screen"] == 2 and left["bbox"] == [-190, 60, 80, 15] and left["app"] == "side.exe" and left["region"] == "top_left"
    assert texts["picture 300 by 200"]["bbox"] == [10, 10, 80, 15] and texts["picture 300 by 200"]["app"] == "main.exe"


def test_regions_are_cut_at_the_screen_edge():
    pipe = make(lambda e: None)
    pad = pipe.tracker.pad
    assert pipe._by_screen([(0, 0, 500, 200)]) == [(200, 0, 500, 200, True), (0, 50, 200, 150, True)]
    # 主屏幕最左边变了一小块：多留的那一圈伸进了副屏，副屏不用读
    assert pipe._by_screen([(200 - pad, 60, 240, 100)]) == [(200, 60, 240, 100, True)]
    assert pipe._by_screen([(210, 60, 214, 100)]) == [(210, 60, 214, 100, True)]
    pipe.tracker.moving = {(150, 60, 260, 100)}
    assert pipe._by_screen([(150, 60, 260, 100)]) == [(200, 60, 260, 100, False), (150, 60, 200, 100, False)]


def test_text_at_a_screen_edge_is_not_cut_off():
    pipe = make(lambda e: None)

    def sides(l, t, r, b):
        return pipe._open_sides(Region(1, np.zeros((b - t, r - l, 3), np.uint8), l, t, [], None))

    assert sides(200, 0, 500, 200) == (False,) * 4 and sides(0, 50, 200, 150) == (False,) * 4
    assert sides(200, 60, 240, 100) == (False, True, True, True)  # 主屏幕最左边：左边外面是另一块屏
    assert sides(150, 60, 200, 150) == (True, True, False, False)


def focus_after_drag(sel, app="notepad.exe", back=False):
    events, at = [], {"rect": (20, 20, 120, 120)}
    win = fake_win([])
    win.list_windows = lambda: [Window("记事本", app, at["rect"], hwnd=1)]
    win.window_rect = lambda hwnd: at["rect"]
    kw = {"sources": [types.SimpleNamespace(name="w", start=lambda: None, sync=lambda w: None, stop=lambda: None,
                                            grab=lambda w: np.zeros((100, 100, 3), np.uint8))]} if sel.mode == ALLOW else {}
    pipe = make(Emitter(events.append), win=win, sel=sel, **kw)
    pipe.start()
    time.sleep(0.4)
    at["rect"] = (-150, 40, -50, 140)
    time.sleep(0.25 if back else 1.2)
    if back:
        at["rect"] = (20, 20, 120, 120)
        time.sleep(1.0)
    pipe.stop()
    pipe.check()
    return [e for e in events if e["type"] == "focus"]


def test_foreground_window_dragged_to_the_other_screen():
    for sel in (Selection(DENY, []), Selection(ALLOW, ["notepad.exe"])):
        first, moved = focus_after_drag(sel)
        assert first["screen"] == 1 and "moved" not in first
        assert moved["screen"] == 2 and moved["moved"] is True and moved["title"] == "记事本" and moved["text"] == "notepad.exe 移到屏幕2"
    _, hidden = focus_after_drag(Selection(DENY, ["chat.exe"]), "chat.exe")
    assert "title" not in hidden and "记事本" not in str(hidden)
    assert len(focus_after_drag(Selection(DENY, []), back=True)) == 1  # 只是路过


def test_moving_is_not_switching():
    e = FocusEvent(app="a.exe", title="Page", screen=2, moved=True)
    assert event_text({"type": "focus", "app": "a.exe", "title": "Page", "moved": True}) == "" and e.describe() == "a.exe 移到屏幕2"


# ---- Windows 10 上可能没有 WebView2 ----

def test_missing_webview2_is_explained(monkeypatch):
    winforms = types.ModuleType("webview.platforms.winforms")
    platforms = types.ModuleType("webview.platforms")
    platforms.winforms = winforms
    monkeypatch.setitem(sys.modules, "webview", types.ModuleType("webview"))
    monkeypatch.setitem(sys.modules, "webview.platforms", platforms)
    assert gui.has_webview2()  # 问不出来：照常打开
    for there in (True, False):
        winforms.is_chromium = there
        assert gui.has_webview2() is there
    opened, answer = [], {}
    user32 = types.SimpleNamespace(MessageBoxW=lambda *a: answer["is"])
    monkeypatch.setattr(gui.ctypes, "windll", types.SimpleNamespace(user32=user32), raising=False)
    monkeypatch.setattr(gui.os, "startfile", opened.append, raising=False)
    for answer["is"] in (7, 6):
        gui.ask_for_webview2()
    assert opened == [gui.WEBVIEW2_URL]


@pytest.mark.parametrize("own, screen", [(96, 150), (144, 150), (144, 100), (None, 150)])
def test_grab_window_of_a_program_that_ignores_scaling(monkeypatch, own, screen):
    """老程序不管屏幕缩放：它把自己画成没缩放的大小，截出来要和屏幕上看到的一样大。"""
    left, top, w, h = 80, 60, 300, 150
    scale = own / 96 * 100 / screen if own else 1.0

    def get_rect(hwnd, ref):
        ref._obj.left, ref._obj.top, ref._obj.right, ref._obj.bottom = left, top, left + w, top + h
        return 1

    def get_bits(dc, bmp, start, lines, buf, info, usage):
        bw, bh = info._obj.biWidth, -info._obj.biHeight
        ww, wh = round(w * scale), round(h * scale)  # 窗口自己画的大小：左半边黑，右半边白
        img = np.zeros((bh, bw, 4), np.uint8)
        img[:wh, ww // 2 : ww] = 255
        buf.raw = img.tobytes()
        return lines

    ok = lambda *a: 1
    user32 = types.SimpleNamespace(GetWindowRect=get_rect, GetWindowDC=ok, ReleaseDC=ok, PrintWindow=ok)
    if own:
        user32.GetDpiForWindow = lambda hwnd: own
    gdi32 = types.SimpleNamespace(CreateCompatibleDC=ok, CreateCompatibleBitmap=ok, SelectObject=ok, GetDIBits=get_bits,
                                  DeleteObject=ok, DeleteDC=ok)
    monkeypatch.setattr(windows, "_load", lambda: (user32, None, None, gdi32))
    monkeypatch.setattr(windows, "screen_scale", lambda s: screen)

    # 窗口四周有 10 像素看不见的边框
    win = dataclasses.replace(EDITOR, rect=(left + 10, top, left + w - 10, top + h - 10))
    img = windows.grab_window(win)
    assert img.shape == (h - 10, w - 20, 3)
    assert img[:, : w // 2 - 13].max() == 0 and img[:, w // 2 - 7 :].min() == 255


def test_waits_for_the_chosen_monitor(monkeypatch):
    """选好的显示器没接上：什么都不看，说明原因，接回来才继续。"""
    asked, events = [], []

    def monitors(n):
        assert n == 0  # 没接上的那块不能去截，也不能换成别的
        asked.append(n)
        return BOTH, SCREENS[:1] if len(asked) < 4 else SCREENS

    monkeypatch.setattr(app, "monitors", monitors)
    app.wait_for_monitor(2, Emitter(events.append), threading.Event(), every=0.01)
    assert len(asked) == 4
    assert [(e["type"], e["state"]) for e in events] == [("lifecycle", "waiting")] and "2" in events[0]["detail"]

    del events[:]
    for n in (0, 1, 2):  # 接着的、或者看全部：不等
        app.wait_for_monitor(n, Emitter(events.append), threading.Event())
    assert events == []

    gone = threading.Event()
    gone.set()  # 等的时候界面要它停
    with pytest.raises(KeyboardInterrupt):
        app.wait_for_monitor(3, Emitter(events.append), gone)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
