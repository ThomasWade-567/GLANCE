"""出错后自己恢复的测试：故意让各个环节出错、卡死、换显示器。"""

import threading
import time

import numpy as np
import pytest

from glance import gui, pipeline
from glance.backends import Frame
from glance.events import Emitter
from glance.objects import ObjectsPlugin
from glance.pipeline import ScreensChanged
from glance.plugins import PluginEntry, PluginRunner
from glance.selection import DENY, Selection

from .test_gui import CHILD, engine, until
from .test_objects import FakeCtx
from .test_pipeline import EDITOR, FakeBackend, FakeOCR, fake_win, make


@pytest.fixture(autouse=True)
def quick(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "RETRY_S", 0.01)
    monkeypatch.setattr(gui, "RETRY_WAITS", (0.1,))
    monkeypatch.setattr(gui, "LOG_DIR", tmp_path)


class Moving(FakeBackend):
    """每次画面都不一样，每次都要重新认字。fail：第几次截图时出错。"""

    def __init__(self, fail=()):
        super().__init__()
        self.fail, self.calls, self.starts = set(fail), 0, 0

    def start(self):
        super().start()
        self.starts += 1

    def latest(self):
        self.calls += 1
        if self.calls in self.fail or "all" in self.fail:
            raise OSError("screen lost")
        return Frame(np.full((100, 200, 3), self.calls * 40 % 256, np.uint8), time.monotonic())


class BadOCR(FakeOCR):
    """第 1 次认字出错，之后都好；每次认出不同的字。"""

    def read(self, img, **options):
        out = super().read(img)
        if len(self.seen) == 1:
            raise RuntimeError("model failed")
        out[0].text = f"line number {'abcdefghijklmnopqrstuvwxyz'[len(self.seen) % 26] * 5}"
        return out


def start(backend, ocr=FakeOCR, win=None, **kw):
    events = []
    pipe = make([backend], Selection(DENY, []), ocr, Emitter(events.append), win or fake_win([EDITOR]), ocr_confirm=1, **kw)
    pipe.start()
    return pipe, events


def recoveries(events):
    return [e["detail"] for e in events if e["type"] == "lifecycle" and e["state"] == "recovered"]


def test_capture_and_ocr_errors_only_restart_that_thread():
    backend = Moving(fail=[3, 8])
    pipe, events = start(backend, BadOCR)
    assert until(lambda: any(e["type"] == "text" for e in events) and backend.starts == 3)
    pipe.check()  # 没有把错误抛给主线程
    pipe.stop()
    assert sorted(d.split(":")[0] for d in recoveries(events)) == ["capture", "capture", "ocr-1"]
    assert pipe.recovered == 3


def test_a_thread_that_keeps_failing_stops_the_pipeline():
    pipe, events = start(Moving(fail=["all"]))
    assert until(lambda: pipe._error is not None)
    with pytest.raises(OSError):
        pipe.check()
    pipe.stop()
    assert len(recoveries(events)) == pipeline.RETRIES


def test_changed_monitors_start_over_at_once():
    layout = [(0, 0, 200, 100)]
    win = fake_win([EDITOR])
    win.layout = lambda: list(layout)
    pipe, events = start(Moving(), win=win)
    time.sleep(0.4)
    pipe.check()
    layout.append((200, 0, 400, 100))
    assert until(lambda: pipe._error is not None)
    with pytest.raises(ScreensChanged):
        pipe.check()
    pipe.stop()
    assert not recoveries(events)


def test_frozen_thread_is_noticed_but_not_a_locked_screen_or_sleep(monkeypatch):
    monkeypatch.setattr(pipeline, "ASLEEP_S", 0.3)
    monkeypatch.setattr(pipeline, "STUCK_S", 0.6)
    hang, locked = threading.Event(), [True]
    backend = FakeBackend()
    normal = backend.latest

    def latest():
        hang.wait()
        return normal()

    backend.latest = latest
    win = fake_win([EDITOR])
    win.locked = lambda: locked[0]
    pipe, _ = start(backend, win=win)

    def watch(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            pipe.check()
            time.sleep(0.02)

    watch(1.2)  # 锁屏时截不了屏，等多久都行
    locked[0] = False
    time.sleep(1.0)  # 主线程也停了这么久 = 电脑睡着了
    pipe.check()
    with pytest.raises(RuntimeError, match="capture"):
        watch(2)
    hang.set()
    pipe.stop()


def test_capture_that_froze_behind_the_lock_screen_is_noticed_soon_after_unlocking(monkeypatch):
    monkeypatch.setattr(pipeline, "ASLEEP_S", 0.3)
    monkeypatch.setattr(pipeline, "STUCK_S", 60)
    monkeypatch.setattr(pipeline, "UNLOCK_S", 0.5)
    hang, locked = threading.Event(), [True]
    backend = FakeBackend()
    backend.latest = lambda: hang.wait() and None
    win = fake_win([EDITOR])
    win.locked = lambda: locked[0]
    pipe, _ = start(backend, win=win)
    try:
        end = time.monotonic() + 1.0
        while time.monotonic() < end:
            pipe.check()
            time.sleep(0.02)
        locked[0] = False
        with pytest.raises(RuntimeError, match="capture"):
            end = time.monotonic() + 3
            while time.monotonic() < end:
                pipe.check()
                time.sleep(0.02)
    finally:
        hang.set()
        pipe.stop()


def test_reading_rests_when_the_pc_is_busy():
    from glance.pace import Pace
    from glance.pipeline import RateControl

    class Slow(FakeOCR):
        def read(self, img, **options):
            time.sleep(0.05)
            return super().read(img)

    counts = {}
    for mode in ("full", "slowest"):
        made = []

        def ocr():
            made.append(Slow())
            return made[-1]

        pipe, _ = start(FakeBackend(), ocr, rate=RateControl(fixed=0.01, pace=Pace(mode)))
        pipe.stop()  # 自己放区域进去，不受变化检测快慢的影响
        pipe._stop.clear()
        for i in range(60):
            pipe.regions._items.append(pipeline.Region(1, np.full((20, 40, 3), i, np.uint8), 0, 0, [], None))
        t = threading.Thread(target=pipe._ocr_loop, args=(made[0],))
        before = len(made[0].seen)
        t.start()
        time.sleep(1.2)
        pipe._stop.set()
        t.join()
        counts[mode] = len(made[0].seen) - before
        assert pipe.stats().slower == (4 if mode == "slowest" else None)
    assert counts["slowest"] * 2.5 < counts["full"], counts


def test_objects_plugin_goes_on_after_an_error():
    plugin = ObjectsPlugin({"every_s": 0.05}, detector_factory=lambda: None, start_thread=False)
    plugin.ctx, calls = FakeCtx(), []
    plugin._stop.wait = lambda s=None: calls.append(("rest", s))

    def step():
        calls.append("step")
        if len(calls) < 5:
            raise RuntimeError("device lost")
        plugin._stop.set()

    plugin.load, plugin.step = lambda: True, step
    plugin._loop()
    assert calls == ["step", ("rest", 2), "step", ("rest", 4), "step"]


def test_builtin_plugin_comes_back_after_a_rest(monkeypatch):
    monkeypatch.setattr("glance.plugins.BUILTIN_REST", 0.3)
    got, full = [], [True]

    class Log:
        def on_event(self, event):
            if full[0]:
                raise OSError("disk full")
            got.append(event)

    said = []
    runner = PluginRunner("builtin:logfile", Log(), PluginEntry("builtin:logfile", max_errors=2), lambda n, d: said.append(d))
    runner.builtin = True
    assert runner.start()
    event = {"type": "text"}
    runner.put(event), runner.put(event)
    assert until(lambda: said) and not runner.wants(event)
    full[0] = False
    assert until(lambda: runner.wants(event), 2)
    runner.put(event)
    assert until(lambda: got)
    runner.stop()


CRASHING = CHILD.replace("gone.wait(20)", "print('boom'); raise SystemExit(75)")


def test_window_restarts_a_crashed_watcher_by_itself(tmp_path):
    flag = tmp_path / "ran"
    code = CHILD.replace("gone.wait(20)", f"""
import pathlib
flag = pathlib.Path({str(flag)!r})
if not flag.exists():
    flag.touch(); print('boom'); raise SystemExit(75)
gone.wait(20)""")
    e = engine(code)
    seen = []
    e.on_change = lambda: seen.append((e.status, e.error))
    e.start()
    assert until(lambda: seen.count((gui.ON, "")) == 2)
    assert any(status == gui.STARTING and "boom" in error for status, error in seen)
    assert "boom" in (tmp_path / "crashes.log").read_text(encoding="utf-8")
    e.close()


def test_pause_while_waiting_to_restart(monkeypatch):
    monkeypatch.setattr(gui, "RETRY_WAITS", (60.0,))
    e = engine(CRASHING)
    e.start()
    assert until(lambda: e.status == gui.STARTING and "boom" in e.error)
    e.stop()
    assert until(lambda: e.status == gui.OFF)
    e.start()  # 人按了开始：不等，马上开
    assert until(lambda: e.status == gui.ON or "boom" in e.error)
    e.close()


def test_window_restarts_a_frozen_watcher(monkeypatch):
    monkeypatch.setattr(gui, "SILENT_S", 1.0)
    e = engine(CHILD.replace("gone.wait(20)", "import time; time.sleep(60)"))
    e.start()
    assert until(lambda: e.status == gui.ON)
    first = e._proc
    assert until(lambda: e._proc is not None and e._proc is not first)
    assert first.poll() is not None
    e.stop()
    e._proc and e._proc.kill()
    e.close()
