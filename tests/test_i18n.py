"""界面语言（中文 / 英文）的测试。

运行：python -m tests.test_i18n
"""

import os
from unittest import mock

from glance import i18n
from glance.textout import TextOutput, describe_screen

TS = 1797231600.0  # 本地时间几点不要紧，只比较时间后面的部分


def lines_of(events):
    out = []
    t = TextOutput(console=False)
    t._write = out.append
    for e in events:
        t(e)
    return [line.split("] ", 1)[1] if line.startswith("[") else line for line in out]


EVENTS = [
    {"type": "lifecycle", "state": "start", "ts": TS, "screens": [
        {"screen": 1, "left": 0, "top": 0, "width": 2560, "height": 1440, "scale": 100},
        {"screen": 2, "left": 2560, "top": 0, "width": 1080, "height": 1920, "scale": None}]},
    {"type": "text", "ts": TS, "text": "Hello", "bbox": [10, 10, 20, 10], "region": "top_right", "screen": 2},
    {"type": "icon", "ts": TS, "name": "low_hp", "state": "appear", "bbox": [0, 0, 10, 10], "region": "bottom_left", "screen": 1},
    {"type": "scene", "ts": TS, "summary": "Editing notes", "changes": "opened Notepad"},
    {"type": "model", "ts": TS, "text": "**Fine**", "trigger": "ask", "question": "What now?"},
    {"type": "lifecycle", "state": "model_budget_reached", "ts": TS, "detail": "limit"},
]


def test_english_output():
    try:
        i18n.set_language("en")
        assert lines_of(EVENTS) == [
            "Screen 1: 2560x1440, landscape, scaling 100%, top-left (0,0)",
            "Screen 2: 1080x1920, portrait, top-left (2560,0)",
            "screen 2 top-right (20,15) Hello",
            "screen 1 bottom-left (5,5) icon low_hp appeared",
            "Scene: Editing notes (opened Notepad)",
            "Question: What now?",
            "Model (ask): Fine",
            "Model paused: limit",
        ]
    finally:
        i18n.set_language("zh")


def test_chinese_is_default():
    assert i18n.lang == "zh"
    assert lines_of(EVENTS)[2] == "屏幕2 右上 (20,15) Hello"
    assert describe_screen(EVENTS[0]["screens"][0]) == "屏幕1：2560x1440 横屏 缩放100% 左上角(0,0)"


def test_auto_follows_system_language():
    with mock.patch.object(i18n.sys, "platform", "linux"):
        with mock.patch.dict(os.environ, {"LC_ALL": "zh_CN.UTF-8"}):
            assert i18n.system_language() == "zh"
        with mock.patch.dict(os.environ, {"LC_ALL": "en_US.UTF-8"}):
            assert i18n.system_language() == "en"
    try:
        assert i18n.setup({"language": "en"}) == "en"
        assert i18n.tr("找到 {n} 个", "Found {n}", n=3) == "Found 3"
        try:
            i18n.setup({"language": "fr"})
        except ValueError:
            pass
        else:
            raise AssertionError("应该报错")
    finally:
        i18n.set_language("zh")


def test_model_prompts_follow_language():
    from glance.scene_plugin import answer_format, default_prompt

    try:
        i18n.set_language("en")
        assert default_prompt().startswith("You are watching") and '"summary"' in answer_format()
    finally:
        i18n.set_language("zh")
    assert default_prompt().startswith("你在实时观察")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
