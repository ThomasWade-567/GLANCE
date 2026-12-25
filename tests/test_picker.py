"""选择界面里不依赖屏幕的部分：软件列表、缩略图、保存什么。不需要 Windows。

运行：python -m tests.test_picker
"""

import base64

import numpy as np

from glance.picker import APPS, HIDE, SCREEN, Choice, card_text, main_window, open_apps, png_base64, shorten, thumbnail
from glance.selection import ALLOW, DENY, Selection
from glance.windows import OWN_CONSOLE, Window


def test_open_apps_skips_tools_and_picker():
    wins = [
        Window("Glance 明眸 - 选择要观察什么", "python.exe", (0, 0, 10, 10)),
        Window("工具条", "x.exe", (0, 0, 10, 10), listed=False),
        Window("无名", "", (0, 0, 10, 10)),
        Window("文档 1", "word.exe", (0, 0, 10, 10)),
        Window("文档 2", "word.exe", (0, 0, 50, 50)),
        Window("设置", "systemsettings.exe", (0, 0, 10, 10)),
        Window("命令提示符", OWN_CONSOLE, (0, 0, 10, 10)),
        Window("Glance 明眸 - 聊天", "chat.exe", (0, 0, 10, 10)),  # 标题碰巧一样的别的软件要留着
    ]
    apps = open_apps(wins, own="python.exe")
    assert list(apps) == ["chat.exe", "systemsettings.exe", "word.exe"]
    assert main_window(apps["word.exe"]).title == "文档 2"  # 最大的那个
    assert main_window([Window("t", "a.exe", (0, 0, 9, 9), minimized=True)]) is None


def test_thumbnail_keeps_ratio_and_never_enlarges():
    assert thumbnail(np.zeros((1440, 2560, 3), np.uint8)).shape == (135, 240, 3)
    assert thumbnail(np.zeros((1000, 500, 3), np.uint8)).shape == (135, 67, 3)
    small = np.zeros((20, 30, 3), np.uint8)
    assert thumbnail(small) is small
    assert base64.b64decode(png_base64(small))[:8] == b"\x89PNG\r\n\x1a\n"


def test_card_text():
    a = Window("文档 1", "word.exe", (0, 0, 10, 10))
    b = Window("文档 2", "word.exe", (0, 0, 50, 50))
    assert "2" in card_text("word.exe", [a, b], False) and "文档 2" in card_text("word.exe", [a, b], False)
    assert "\n" in card_text("word.exe", [a], True)  # 屏蔽的软件：说明为什么是黑图
    mini = Window("设置", "applicationframehost.exe", (0, 0, 9, 9), minimized=True)
    assert card_text("applicationframehost.exe", [mini], False) != card_text("x.exe", [mini], False)
    assert card_text("x.exe", [], False) != card_text("x.exe", [mini], False)


def test_shorten():
    assert shorten("abc", 5) == "abc"
    assert shorten("abcdefgh", 5) == "abcd…"


def test_choice_result_per_tab():
    c = Choice.from_selection(Selection(DENY, ["chat.exe"], 2))
    assert c.hide == {"chat.exe"} and c.watch == set() and c.monitor == 2
    assert c.result(SCREEN) == Selection(DENY, ["chat.exe"], 2)
    assert c.result(HIDE) == Selection(DENY, ["chat.exe"], 2)
    assert c.result(APPS) is None  # 应用页一个都没选：不能保存
    c.watch.add("game.exe")
    assert c.result(APPS) == Selection(ALLOW, ["game.exe"], 0)  # 白名单不限显示器
    c = Choice.from_selection(Selection(ALLOW, ["game.exe"]))
    assert c.watch == {"game.exe"} and c.hide == set()
    assert "game.exe" in c.summary(APPS) and "game.exe" not in c.summary(SCREEN)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
