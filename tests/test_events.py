"""事件格式和文字输出的测试（不需要 Windows，也不需要屏幕）。

运行：python -m tests.test_events
"""

import contextlib
import io
import json
import tempfile
from datetime import datetime
from pathlib import Path

from glance import i18n
from glance.events import (Emitter, FocusEvent, FrameChangeEvent, IconEvent, LifecycleEvent, StatsEvent,
                           TextEvent, WindowEvent, region_of)
from glance.selection import ALLOW, Selection, read_config, save
from glance.textout import TextOutput
from glance.windows import Window, app_at

SCREENS = [
    {"screen": 1, "left": 0, "top": 0, "width": 3840, "height": 2160, "scale": 150},
    {"screen": 2, "left": -1080, "top": 0, "width": 1080, "height": 1920, "scale": None},
]


def run(events):
    """把事件依次交给 TextOutput，返回 (控制台输出, 日志内容)。"""
    out, log = io.StringIO(), io.StringIO()
    emit = Emitter(TextOutput(log))
    with contextlib.redirect_stdout(out):
        for e in events:
            emit(e)
    return out.getvalue(), log.getvalue()


def test_common_fields():
    collected = []
    emit = Emitter(collected.append)
    emit(LifecycleEvent(state="start"))
    emit(TextEvent(frame=3, text="hi", screen=1, bbox=[1, 2, 3, 4], region="top_left"))
    a, b = collected
    assert a["schema"] == 1 and a["type"] == "lifecycle" and a["seq"] == 1
    assert b["type"] == "text" and b["seq"] == 2 and b["frame"] == 3
    assert isinstance(b["ts"], float)
    assert "confidence" not in b  # 没有置信度就不输出
    assert list(b)[:5] == ["schema", "type", "seq", "ts", "frame"]
    assert b["source"] == "core:ocr" and a["source"] == "core"
    json.dumps(b)  # 能变成 JSON


def test_v04_common_fields():
    t = TextEvent(text="hi", screen=2, bbox=[1, 2, 3, 4], region="top").to_dict()
    assert t["source"] == "core:ocr" and t["modality"] == "screen" and t["priority"] == "normal"
    assert t["location"] == {"space": "screen", "screen": 2, "bbox": [1, 2, 3, 4]}
    assert t["text"] == "hi"  # text 事件的 text 还是读到的那行字
    life = LifecycleEvent(state="start").to_dict()
    assert life["source"] == "core" and "location" not in life and "text" not in life
    stats = StatsEvent(fps=1, dropped_frames=0, dropped_regions=0, ocr_queue=0, capture_ms=1, detect_ms=1,
                       ocr_ms=0, backend="mss").to_dict()
    assert stats["priority"] == "low" and stats["source"] == "core:stats"
    fc = FrameChangeEvent(bbox=[0, 0, 5, 5], screen=1, region="center").to_dict()
    assert fc["priority"] == "low" and fc["source"] == "core:change" and "text" not in fc
    # 自己写的值优先
    assert TextEvent(text="x", screen=1, bbox=[0, 0, 1, 1], region="top", priority="high",
                     source="rule:a.b").to_dict()["priority"] == "high"


def test_v04_human_text():
    try:
        icon = IconEvent(name="coin", pack="p", state="appear", bbox=[0, 0, 1, 1], screen=1, region="top_right")
        assert icon.to_dict()["text"] == "右上出现图标 coin"
        assert IconEvent(name="coin", pack="p", state="gone", bbox=[0, 0, 1, 1], screen=1,
                         region="top_right").text == "右上的图标 coin 消失了"
        assert FocusEvent(app="chrome.exe", title="新标签页", screen=1).text == "切换到 chrome.exe：新标签页"
        assert FocusEvent(app="keepass.exe", screen=1).text == "切换到 keepass.exe"  # 没标题就不提标题
        assert WindowEvent(app="a.exe", title="t", screen=2, moved=True).text == "窗口 a.exe 移到屏幕2"
        i18n.set_language("en")
        assert IconEvent(name="coin", pack="p", state="appear", bbox=[0, 0, 1, 1], screen=1,
                         region="top_right").text == "Icon coin appeared (top-right)"
        assert FocusEvent(app="chrome.exe", screen=1).text == "Switched to chrome.exe"
    finally:
        i18n.set_language("zh")


def test_focus_without_title():
    d = FocusEvent(app="keepass.exe", screen=1).to_dict()
    assert "title" not in d and d["app"] == "keepass.exe"


def test_region_of():
    assert region_of(0, 0, 300, 300) == "top_left"
    assert region_of(150, 150, 300, 300) == "center"
    assert region_of(299, 0, 300, 300) == "top_right"
    assert region_of(0, 299, 300, 300) == "bottom_left"


def test_text_output_matches_v01():
    ts = datetime(2026, 12, 9, 12, 34, 56).timestamp()
    console, log = run([
        LifecycleEvent(state="start", screens=SCREENS),
        TextEvent(ts=ts, text="任务完成", screen=2, bbox=[-1000, 100, 61, 20], region="top_left"),
        WindowEvent(ts=ts, app="game.exe", title="x" * 50, screen=1, moved=True),
        FocusEvent(ts=ts, app="game.exe", title="Game", screen=1),  # v0.1 没有，不显示
        LifecycleEvent(state="stop"),
    ])
    s1 = "屏幕1：3840x2160 横屏 缩放150% 左上角(0,0)"
    s2 = "屏幕2：1080x1920 竖屏 左上角(-1080,0)"
    text = "[12:34:56] 屏幕2 左上 (-970,110) 任务完成"
    window = f"[12:34:56] 窗口移到{s1}：game.exe {'x' * 40}"
    assert console.splitlines() == [s1, s2, text, window, "已停止。"]
    assert log.splitlines() == [s1, s2, text, window]


def test_single_screen_has_no_screen_prefix():
    ts = datetime(2026, 12, 9, 8, 0, 1).timestamp()
    console, _ = run([
        LifecycleEvent(state="start", screens=SCREENS[:1]),
        TextEvent(ts=ts, text="Hello", screen=1, bbox=[10, 20, 31, 11], region="bottom_right"),
    ])
    assert console.splitlines()[-1] == "[08:00:01] 右下 (25,25) Hello"


def test_app_at():
    wins = [
        Window("浮层", "overlay.exe", (0, 0, 100, 100), click_through=True),
        Window("聊天", "chat.exe", (0, 0, 50, 50)),
        Window("游戏", "game.exe", (0, 0, 100, 100)),
    ]
    assert app_at(wins, 10, 10) == "chat.exe"
    assert app_at(wins, 80, 80) == "game.exe"
    assert app_at(wins, 10, 10, lambda a: a == "game.exe") == "game.exe"
    assert app_at(wins, 500, 500) == ""


def test_save_keeps_other_settings():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        path.write_text('{"mode": "deny", "apps": [], "focus_title": false}', encoding="utf-8")
        save(Selection(ALLOW, ["game.exe"]), path)
        assert read_config(path) == {"mode": "allow", "apps": ["game.exe"], "other_apps": [], "focus_title": False, "monitor": 0}


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
