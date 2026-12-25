"""窗口选择的测试：用假的窗口位置检查哪些像素被涂黑。不需要 Windows。

运行：python -m tests.test_selection
"""

import tempfile
from pathlib import Path

import numpy as np

from glance.selection import ALLOW, DENY, Selection, compose, hidden_mask, load, save, see_through_overlays
from glance.windows import Window

SCREEN = {"left": 0, "top": 0, "width": 100, "height": 100}
# 从最上层到最下层：聊天窗口盖在游戏上，最下面是桌面
CHAT = Window("聊天", "chat.exe", (60, 60, 90, 90))
GAME = Window("游戏", "game.exe", (0, 0, 80, 80))
DESKTOP = Window("Program Manager", "explorer.exe", (0, 0, 100, 100))


def fake_grab(win):
    """假装截到了窗口：整块填成 200（窗口内容）。"""
    l, t, r, b = win.rect
    return np.full((b - t, r - l, 3), 200, dtype=np.uint8)


def test_allow_shows_only_chosen_window():
    frame = compose([CHAT, GAME, DESKTOP], Selection(ALLOW, ["game.exe"]), SCREEN, fake_grab)
    assert frame[10, 10, 0] == 200  # 游戏可以看
    assert frame[70, 70, 0] == 200  # 被聊天窗口盖住的地方，看到的也是游戏自己的画面
    assert frame[85, 85, 0] == 0  # 聊天窗口在游戏外的部分是黑的
    assert frame[95, 5, 0] == 0  # 桌面是黑的


def test_deny_blacks_out_visible_part():
    mask = hidden_mask([GAME, CHAT, DESKTOP], Selection(DENY, ["chat.exe"]), SCREEN)
    # 游戏（不透明）盖在聊天窗口上：被盖住的地方屏幕上看不到，不用涂
    assert mask[70, 70]
    assert not mask[85, 85]  # 露出来的部分涂黑
    assert not mask[75, 75]  # 游戏窗口边缘 8 像素（圆角）不算挡住
    assert mask[10, 10] and mask[95, 5]


def test_deny_maximized_window_behind_others():
    """屏蔽的软件最大化、但被别的窗口挡在后面：只涂露出来的地方，不是整个屏幕。"""
    claude = Window("Claude", "claude.exe", (0, 0, 100, 100))
    chrome = Window("Chrome", "chrome.exe", (0, 0, 100, 60))
    mask = hidden_mask([chrome, claude], Selection(DENY, ["claude.exe"]), SCREEN)
    assert mask[30, 50] and not mask[80, 50]


def test_deny_translucent_window_does_not_cover():
    on_top = Window("半透明", "overlay.exe", (0, 0, 100, 100), layered=True)
    through = Window("浮层", "overlay.exe", (0, 0, 100, 100), click_through=True)
    mask = hidden_mask([on_top, through, CHAT], Selection(DENY, ["chat.exe"]), SCREEN)
    assert not mask[70, 70] and not mask[85, 85]


def test_see_through_overlays():
    sel = Selection(DENY, ["chat.exe"])
    game = Window("游戏", "game.exe", (0, 0, 80, 80), hwnd=1)
    layer = Window("浮层", "chat.exe", (0, 0, 100, 100), layered=True, hwnd=2)
    assert see_through_overlays([layer, game], sel, 1) == (game, [layer])
    none = (None, [])
    assert see_through_overlays([layer, game], sel, 2) == none  # 正在用聊天软件
    assert see_through_overlays([game, layer], sel, 1) == none  # 在游戏下面
    small = Window("小窗", "chat.exe", (0, 0, 40, 40), layered=True, hwnd=3)
    solid = Window("聊天", "chat.exe", (0, 0, 100, 100), hwnd=4)
    assert see_through_overlays([small, game], sel, 1) == none  # 只盖住一角
    assert see_through_overlays([solid, game], sel, 1) == none  # 不透明：本来就看不到游戏
    assert see_through_overlays([layer, game], Selection(DENY, []), 1) == none  # 没屏蔽它
    assert see_through_overlays([layer, game], Selection(DENY, ["chat.exe", "game.exe"]), 1) == none  # 游戏也屏蔽了


def test_minimized_and_overlay_skipped():
    mini = Window("游戏", "game.exe", (0, 0, 100, 100), minimized=True)
    overlay = Window("浮层", "game.exe", (0, 0, 100, 100), click_through=True)
    frame = compose([overlay, mini], Selection(ALLOW, ["game.exe"]), SCREEN, fake_grab)
    assert not frame.any()


def test_second_monitor_offset():
    screen2 = {"left": 100, "top": 0, "width": 100, "height": 100}
    win = Window("游戏", "game.exe", (50, 0, 160, 50))  # 一部分在第一块屏幕上
    frame = compose([win], Selection(ALLOW, ["game.exe"]), screen2, fake_grab)
    assert frame[10, 30, 0] == 200 and frame[10, 70, 0] == 0 and frame[60, 30, 0] == 0


def test_save_and_load():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        assert load(path) is None
        save(Selection(ALLOW, ["Game.exe", "chrome.exe"]), path)
        sel = load(path)
        assert sel.mode == ALLOW and sel.apps == ["chrome.exe", "game.exe"]
        assert sel.monitor == 0  # 旧配置没有 monitor：看全部


def test_save_keeps_other_settings_and_monitor():
    import json

    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        path.write_text('{"mode": "allow", "apps": ["a.exe"], "ocr_threads": 2}', encoding="utf-8")
        save(Selection(DENY, ["b.exe"], 2), path)
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data == {"mode": "deny", "apps": ["b.exe"], "other_apps": ["a.exe"], "ocr_threads": 2, "monitor": 2}
        assert load(path).monitor == 2
        for bad in ("-1", "true", '"1"'):
            path.write_text('{"mode": "deny", "monitor": %s}' % bad, encoding="utf-8")
            try:
                load(path)
            except ValueError:
                continue
            raise AssertionError(bad)


def test_black_out_saved_for_capture_tools():
    import tempfile

    import numpy as np

    from glance.selection import black_out_saved

    mon = {"left": 0, "top": 0, "width": 40, "height": 20}
    wins = [Window("chat", "chat.exe", (0, 0, 20, 20)), Window("game", "game.exe", (20, 0, 40, 20))]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        shot = np.full((20, 40, 3), 255, np.uint8)
        black_out_saved(shot, wins, mon, path=path)  # 还没选过：不涂
        assert shot.min() == 255
        path.write_text('{"mode": "deny", "apps": ["chat.exe"]}', encoding="utf-8")
        black_out_saved(shot, wins, mon, overlays=[(30, 0, 40, 5)], path=path)
        assert shot[:, :20].max() == 0 and shot[10:, 20:].min() == 255 and shot[:5, 30:].max() == 0


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
