"""图标识别的测试：用画出来的假图标和假截图，不需要 Windows。

运行：python -m pytest tests/test_icons.py
"""

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from glance import icons
from glance.backends import Frame
from glance.events import Emitter
from glance.icon_tools import test as icon_test
from glance.pipeline import Pipeline, RateControl, WinApi
from glance.selection import DENY, Selection
from glance.windows import Window, app_at


@pytest.fixture(autouse=True)
def enough_time(monkeypatch):
    """电脑忙的时候 20 毫秒不够找完，图标就「没找到」了：除了测超时的那个，别的测试不限时间。"""
    monkeypatch.setattr(icons, "BUDGET", 60.0)


def coin() -> np.ndarray:
    """一个 24x24 的「金币」：黄色圆 + 中间一个字母，四角透明（BGRA）。"""
    img = np.zeros((24, 24, 4), dtype=np.uint8)
    cv2.circle(img, (12, 12), 11, (0, 200, 255, 255), -1)
    cv2.putText(img, "G", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 90, 140, 255), 2)
    return img


def star() -> np.ndarray:
    img = np.zeros((20, 20, 4), dtype=np.uint8)
    pts = np.array([[10, 0], [13, 7], [20, 7], [14, 12], [16, 20], [10, 15], [4, 20], [6, 12], [0, 7], [7, 7]])
    cv2.fillPoly(img, [pts], (255, 255, 255, 255))
    return img


def paste(bg: np.ndarray, icon: np.ndarray, x: int, y: int) -> None:
    """把带透明的图标贴到 BGR 背景上。"""
    h, w = icon.shape[:2]
    a = icon[:, :, 3:4] / 255.0
    bg[y:y + h, x:x + w] = (icon[:, :, :3] * a + bg[y:y + h, x:x + w] * (1 - a)).astype(np.uint8)


def scene(bg_value=(60, 40, 30)) -> np.ndarray:
    rng = np.random.default_rng(1)
    img = np.full((200, 300, 3), bg_value, dtype=np.uint8)
    img = cv2.add(img, rng.integers(0, 20, img.shape, dtype=np.uint8))  # 有点纹理的背景
    return img


def make_pack(d: Path, meta: dict | None = None, **imgs) -> Path:
    folder = d / "game"
    folder.mkdir()
    for name, img in imgs.items():
        icons.imwrite(folder / f"{name}.png", img)
    if meta:
        (folder / "pack.json").write_text(json.dumps(meta), encoding="utf-8")
    return folder


def test_find_with_transparency_and_dedupe():
    with tempfile.TemporaryDirectory() as d:
        pack = icons.load_pack(make_pack(Path(d), gold_coin=coin(), star=star()))
        img = scene()
        paste(img, coin(), 40, 50)
        paste(img, coin(), 200, 120)
        paste(img, star(), 120, 30)
        found, timed_out = icons.find(img, pack.templates(100), pack.threshold, budget=None)
        assert not timed_out
        got = sorted((f.name, f.bbox[0], f.bbox[1]) for f in found)
        assert got == [("gold_coin", 40, 50), ("gold_coin", 200, 120), ("star", 120, 30)], got
        # 背景换颜色也能找到：透明的四角不参与比较
        img2 = scene((10, 120, 10))
        paste(img2, coin(), 70, 70)
        found, _ = icons.find(img2, pack.templates(100), pack.threshold, budget=None)
        assert [(f.name, f.bbox[:2]) for f in found] == [("gold_coin", [70, 70])]


def test_no_false_positive_on_plain_screen():
    with tempfile.TemporaryDirectory() as d:
        pack = icons.load_pack(make_pack(Path(d), gold_coin=coin(), star=star()))
        found, _ = icons.find(scene(), pack.templates(100), pack.threshold, budget=None)
        assert found == []
        black = np.zeros((100, 100, 3), dtype=np.uint8)  # 涂黑的区域、纯色区域
        assert icons.find(black, pack.templates(100), pack.threshold, budget=None)[0] == []
        # 白色剪影星星：一大片白色里不能到处「找到」它
        white = np.full((100, 100, 3), 255, dtype=np.uint8)
        assert icons.find(white, pack.templates(100), pack.threshold, budget=None)[0] == []


def test_screen_scaling():
    """图标在 100% 的屏幕上截的，屏幕现在是 150%：模板要先放大。"""
    with tempfile.TemporaryDirectory() as d:
        pack = icons.load_pack(make_pack(Path(d), {"scale": 100}, gold_coin=coin()))
        big = cv2.resize(coin(), None, fx=1.5, fy=1.5, interpolation=cv2.INTER_LINEAR)
        img = scene()
        paste(img, big, 100, 80)
        assert icons.find(img, pack.templates(100), pack.threshold, budget=None)[0] == []
        found, _ = icons.find(img, pack.templates(150), pack.threshold, budget=None)
        assert len(found) == 1 and found[0].bbox[2] == 36


def test_pack_json_options():
    with tempfile.TemporaryDirectory() as d:
        pack = icons.load_pack(make_pack(Path(d), {"apps": ["Game.exe"], "threshold": 0.8, "scales": [0.5]},
                                         gold_coin=coin()))
        assert pack.apps == ["game.exe"] and pack.threshold == 0.8
        assert sorted(t.image.shape[0] for t in pack.templates(100)) == [12, 24]
        m = icons.IconMatcher([pack], [(1, {})], lambda s: 100)
        img = scene()
        paste(img, coin(), 10, 10)
        assert m.match(img, 1, "chrome.exe") == []  # 不在指定的程序里，不找
        assert len(m.match(img, 1, "game.exe")) == 1


def test_budget_counts_timeouts(monkeypatch):
    monkeypatch.setattr(icons, "BUDGET", 0.0)
    with tempfile.TemporaryDirectory() as d:
        many = {f"i{n}": coin() for n in range(40)}
        pack = icons.load_pack(make_pack(Path(d), **many))
        m = icons.IconMatcher([pack], [(1, {})], lambda s: 100)
        big = np.random.default_rng(0).integers(0, 255, (1000, 1500, 3), dtype=np.uint8)
        m.match(big, 1, "")
        assert m.timeouts == 1


def test_tracker_appear_once_then_gone():
    t = icons.IconTracker(gone_after=0.5)
    coin_here = icons.Found("gold_coin", "game", [10, 10, 24, 24], 0.97)
    region = (0, 0, 100, 100)
    assert [s for s, _ in t.update(region, [coin_here], 1.0)] == ["appear"]
    assert t.update(region, [icons.Found("gold_coin", "game", [11, 10, 24, 24], 0.96)], 1.5) == []  # 还在：不重复报
    assert t.update(region, [], 2.0) == []  # 这次没找到：开始计时
    assert t.pending
    assert t.tick(2.3) == []
    assert [s for s, _ in t.tick(2.6)] == ["gone"]
    assert not t.pending
    # 别的区域找完不影响这个区域的图标
    t.update(region, [coin_here], 3.0)
    assert t.update((200, 200, 300, 300), [], 3.1) == [] and not t.pending


def test_icon_test_command():
    with tempfile.TemporaryDirectory() as d:
        folder = make_pack(Path(d), gold_coin=coin(), star=star())
        img = scene()
        paste(img, coin(), 40, 50)
        shot = Path(d) / "截图.png"
        icons.imwrite(shot, img)
        assert icon_test(shot, ["game"], [folder.parent], 100) == 1


def test_pipeline_icon_events():
    """接进管线：图标出现发 icon 事件；不启用图标包时不开图标线程。"""
    with tempfile.TemporaryDirectory() as d:
        pack = icons.load_pack(make_pack(Path(d), gold_coin=coin()))
    monitor = {"left": 0, "top": 0, "width": 300, "height": 200}
    img = scene()
    paste(img, coin(), 40, 50)

    class Backend:
        name, signals_change = "fake", False

        def start(self):
            pass

        def latest(self):
            return Frame(img.copy(), time.monotonic())

        def stop(self):
            pass

    class NoOCR:
        def read(self, _):
            return []

    win = WinApi(lambda: [Window("游戏", "game.exe", (0, 0, 300, 200), hwnd=1)], lambda: 1, app_at, lambda h: None)
    events = []
    matcher = icons.IconMatcher([pack], [(1, monitor)], lambda s: 100)
    pipe = Pipeline(Selection(DENY, []), [Backend()], monitor, [(1, monitor)], NoOCR, Emitter(events.append),
                    rate=RateControl(fixed=0.01), win=win, icons=matcher)
    pipe.start()
    time.sleep(0.4)
    pipe.stop()
    pipe.check()
    got = [e for e in events if e["type"] == "icon"]
    assert len(got) == 1, got
    e = got[0]
    assert e["name"] == "gold_coin" and e["state"] == "appear" and e["bbox"] == [40, 50, 24, 24]
    assert e["app"] == "game.exe" and e["region"] == "top_left" and e["score"] > 0.9
    assert pipe.stats().icon_timeouts == 0
    plain = Pipeline(Selection(DENY, []), [Backend()], monitor, [(1, monitor)], NoOCR, lambda e: None, win=win)
    assert not any(t.name == "icons" for t in plain._threads) and plain.stats().to_dict().get("icon_ms") is None
