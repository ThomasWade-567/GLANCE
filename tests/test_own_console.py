"""不看 Glance 自己的黑窗口：用假的 Windows 接口和假窗口检查。不需要 Windows。

运行：python -m tests.test_own_console
"""

import time
from types import SimpleNamespace

import numpy as np
import pytest

from glance import windows
from glance.pipeline import Pipeline
from glance.selection import ALLOW, DENY, Selection, hidden_mask
from glance.windows import OWN_CONSOLE, Window

from .test_pipeline import MONITOR, SCREENS, FakeBackend, FakeOCR, fake_win

SCREEN = {"left": 0, "top": 0, "width": 100, "height": 100}


def fake_api(monkeypatch, console, owner, visible=True, tty=True):
    user32 = SimpleNamespace(GetAncestor=lambda hwnd, flag: owner, IsWindowVisible=lambda hwnd: visible)
    kernel32 = SimpleNamespace(GetConsoleWindow=lambda: console)
    monkeypatch.setattr(windows, "_load", lambda: (user32, kernel32, None, None))
    monkeypatch.setattr(windows.sys, "stdout", SimpleNamespace(isatty=lambda: tty))


def test_finds_the_window_it_prints_in(monkeypatch):
    fake_api(monkeypatch, console=5, owner=5)  # 老式黑窗口：就是它自己
    assert windows.own_console() == 5
    fake_api(monkeypatch, console=5, owner=9)  # Windows Terminal：替身的主人
    assert windows.own_console() == 9


def test_no_own_window(monkeypatch):
    fake_api(monkeypatch, console=None, owner=None)
    assert windows.own_console() == 0
    fake_api(monkeypatch, console=5, owner=5, visible=False)  # 编辑器里的终端：只有看不见的替身
    assert windows.own_console() == 0
    fake_api(monkeypatch, console=5, owner=9, tty=False)  # 输出转到了文件，黑窗口里没有它打印的字
    assert windows.own_console() == 0
    monkeypatch.setattr(windows.sys, "stdout", None)  # pythonw：没有输出
    assert windows.own_console() == 0


@pytest.mark.parametrize("sel", [Selection(DENY, []), Selection(DENY, ["windowsterminal.exe"]),
                                 Selection(ALLOW, ["windowsterminal.exe"]), Selection(ALLOW, [OWN_CONSOLE])])
def test_never_watched(sel):
    assert not sel.keeps(OWN_CONSOLE)


def test_only_that_window_is_blacked_out():
    own = Window("Glance", OWN_CONSOLE, (0, 0, 50, 100))
    other = Window("PowerShell", "windowsterminal.exe", (50, 0, 100, 100))
    mask = hidden_mask([own, other], Selection(DENY, []), SCREEN)
    assert not mask[:, :50].any() and mask[:, 50:].all()


def test_pipeline_keeps_it_out():
    """自己的黑窗口在前台：画面里是黑的，focus 不带标题；旁边另一个终端照常看得见。"""
    own = Window("我的标题", OWN_CONSOLE, (0, 0, 50, 100), hwnd=1)
    other = Window("PowerShell", "windowsterminal.exe", (50, 0, 100, 100), hwnd=2)
    got = []
    pipe = Pipeline(Selection(DENY, []), [FakeBackend()], MONITOR, SCREENS, FakeOCR, got.append, win=fake_win([own, other]), ocr_confirm=1)
    pipe.start()
    end = time.monotonic() + 5
    while time.monotonic() < end and not (pipe.grab() is not None and any(e.type == "focus" for e in got)):
        time.sleep(0.02)
    shot = pipe.grab()
    pipe.stop()
    assert not np.any(shot[:, :50]) and np.any(shot[:, 50:])
    focus = next(e for e in got if e.type == "focus")
    assert focus.app == OWN_CONSOLE and focus.title is None


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
