"""状态行（glance/state.py）的测试：假的事件，不需要屏幕。

运行：python -m tests.test_state
"""

from glance.state import StateWatch, state_line

T0 = 1_800_000_000.0


class Ctx:
    def __init__(self, events):
        self.events = events

    def now(self):
        return T0

    def recent(self, kind, seconds):
        return [e for e in self.events if e["type"] == kind and e["ts"] >= T0 - seconds]


def test_empty():
    assert state_line(Ctx([]), None, None) == "now: nothing seen yet"


def test_full_line():
    events = [
        {"type": "motion", "kind": "turn", "text": "视角向左转约 90°", "ts": T0 - 2},
        {"type": "motion", "kind": "move_start", "direction": "forward", "text": "开始往前走", "ts": T0 - 3},
        {"type": "motion", "kind": "turn", "text": "很久以前的转动", "ts": T0 - 60},
        {"type": "icon", "state": "appear", "name": "生命值低", "ts": T0 - 20},
        {"type": "icon", "state": "appear", "name": "已消失", "ts": T0 - 20},
        {"type": "icon", "state": "gone", "name": "已消失", "ts": T0 - 10},
        {"type": "rule", "name": "hp", "text": "血量 30%", "ts": T0 - 1},
        {"type": "text", "app": "game.exe", "text": "获得了 铁锭", "ts": T0 - 4},
        {"type": "text", "app": "game.exe", "text": "获得了 铁锭", "ts": T0 - 3, "confidence": 0.72},
        {"type": "text", "app": "chrome.exe", "text": "别的窗口", "ts": T0 - 2},
        {"type": "uia", "app": "game.exe", "text": "按 E 打开背包", "ts": T0 - 1},
        {"type": "text", "app": "game.exe", "text": "太旧了", "ts": T0 - 30},
    ]
    line = state_line(Ctx(events), {"app": "game.exe", "title": "Block Game"}, {"name": "夜晚", "score": 0.84, "app": "game.exe"})
    assert line == ("now: game.exe — Block Game | looks like: 夜晚 (guess 84%) | moving (estimate): forward for 3 s | "
                    "just now (estimate): 视角向左转约 90° (2 s ago) | icons on screen (image match): 生命值低 | rules: 血量 30% | "
                    "text: 获得了 铁锭 (ocr 72%) / 按 E 打开背包 (uia)"), line


def test_stopped_walking_is_not_moving():
    events = [
        {"type": "motion", "kind": "move_start", "direction": "forward", "text": "开始往前走", "ts": T0 - 30},
        {"type": "motion", "kind": "move_stop", "direction": "forward", "text": "停下了（往前走了约 25 秒）", "ts": T0 - 5},
    ]
    line = state_line(Ctx(events), {"app": "game.exe"}, None)
    assert "moving" not in line and "just now (estimate): 停下了（往前走了约 25 秒） (5 s ago)" in line, line


def test_label_from_other_app_is_hidden():
    line = state_line(Ctx([]), {"app": "claude.exe"}, {"name": "背包", "score": 0.99, "app": "game.exe"})
    assert "looks like" not in line, line


# ---- 开关、勾选框（v0.5，UIA 读到的状态）----


def uia_ev(name, state, ts, role="toggle", app="SystemSettings.exe"):
    return {"type": "uia", "app": app, "role": role, "name": name, "state": state, "text": f"{name} ({state})", "ts": ts}


def test_state_line_lists_controls():
    events = [
        {"type": "focus", "app": "SystemSettings.exe", "ts": T0 - 50},
        uia_ev("Bluetooth", "on", T0 - 40),
        uia_ev("Wi-Fi", "off", T0 - 40),
        uia_ev("Bluetooth", "off", T0 - 5),  # 拨过：写最新的
        uia_ev("Dark", "selected", T0 - 40, role="radio_button"),
        uia_ev("Light", "not selected", T0 - 40, role="radio_button"),  # 没选中的单选不写
        uia_ev("Remember me", "on", T0 - 40, role="check_box", app="chrome.exe"),  # 别的程序
        {"type": "uia", "app": "SystemSettings.exe", "role": "button", "name": "Add device", "state": "disabled",
         "text": "Add device (disabled)", "ts": T0 - 1},  # 普通按钮：只在 text 里
    ]
    line = state_line(Ctx(events), {"app": "SystemSettings.exe", "title": "Settings"}, None)
    assert "controls (uia): Wi-Fi [off], Dark [selected], Bluetooth [off]" in line, line
    assert "Light" not in line and "Remember" not in line
    assert "text: Add device (disabled)" in line, line


def test_controls_of_the_last_page_are_dropped():
    focus = {"app": "msedge.exe", "title": "Page"}
    seen = [{"type": "controls", "app": "msedge.exe", "controls": [{"name": "Remind me", "state": "on"}, {"name": "Dark", "state": "off"}], "ts": T0 - 40},
            uia_ev("Remind me", "on", T0 - 40, role="check_box", app="msedge.exe"), uia_ev("Dark", "off", T0 - 40, app="msedge.exe")]
    assert "controls (uia): Remind me [on], Dark [off]" in state_line(Ctx(seen), focus, None)
    left = {"type": "controls", "app": "msedge.exe", "controls": [{"name": "Dark", "state": "off"}], "ts": T0 - 20}
    line = state_line(Ctx([*seen, left]), focus, None)
    assert "controls (uia): Dark [off]" in line and "Remind" not in line, line
    assert "controls" not in state_line(Ctx([*seen, left | {"controls": []}]), focus, None)  # 都不在了，或者不再读了


def test_push_control_flip():
    w = StateWatch(settle_s=2, min_gap_s=5)
    w.feed({"type": "focus", "app": "SystemSettings.exe", "title": "Settings", "ts": T0})
    w.feed(uia_ev("Bluetooth", "on", T0 + 0.5))
    w.feed(uia_ev("Wi-Fi", "on", T0 + 0.5))
    assert w.tick(T0 + 3).startswith("now: SystemSettings.exe")  # 第一次读到的开关不推
    w.feed(uia_ev("Bluetooth", "off", T0 + 10))
    assert w.tick(T0 + 11) is None  # 还没稳住
    assert w.tick(T0 + 12.5) == "Bluetooth: off (was on)"
    # 拨过去又拨回来：不推
    w.feed(uia_ev("Wi-Fi", "off", T0 + 20))
    w.feed(uia_ev("Wi-Fi", "on", T0 + 21))
    assert w.tick(T0 + 30) is None


def test_push_radio_says_only_the_selected_one():
    w = StateWatch(settle_s=0, min_gap_s=0)
    w.feed({"type": "focus", "app": "SystemSettings.exe", "ts": T0})
    w.feed(uia_ev("Dark", "selected", T0 + 1, role="radio_button"))
    w.feed(uia_ev("Light", "not selected", T0 + 1, role="radio_button"))
    w.tick(T0 + 2)
    w.feed(uia_ev("Dark", "not selected", T0 + 5, role="radio_button"))
    w.feed(uia_ev("Light", "selected", T0 + 5, role="radio_button"))
    assert w.tick(T0 + 6) == "Light: selected (was not selected)"


def test_push_ignores_duplicate_names_and_plain_buttons():
    w = StateWatch(settle_s=0, min_gap_s=0)
    w.feed({"type": "focus", "app": "a.exe", "ts": T0})
    w.feed(uia_ev("Enable", "on", T0 + 1, app="a.exe"))
    w.feed(uia_ev("Enable", "off", T0 + 1, app="a.exe"))  # 同一次读到两个同名的
    w.tick(T0 + 2)
    w.feed(uia_ev("Enable", "on", T0 + 5, app="a.exe"))
    w.feed(uia_ev("Save", "disabled", T0 + 5, role="button", app="a.exe"))
    w.feed(uia_ev("Save", None, T0 + 6, role="button", app="a.exe"))
    assert w.tick(T0 + 7) is None
    off = StateWatch(settle_s=0, min_gap_s=0, controls=False)
    off.feed({"type": "focus", "app": "a.exe", "ts": T0})
    off.tick(T0 + 1)
    off.feed(uia_ev("X", "on", T0 + 2, app="a.exe"))
    off.feed(uia_ev("X", "off", T0 + 3, app="a.exe"))
    assert off.tick(T0 + 4) is None



def test_closed_window_in_state_line_and_push():
    """前台窗口关掉了：状态行写 just closed，推送开头写 closed（哪怕前台又回到了上次推送时的程序）。"""
    events = [
        {"type": "focus", "app": "explorer.exe", "title": "glance-try", "ts": T0 - 30},
        {"type": "focus", "app": "explorer.exe", "title": "glance-try", "ts": T0 - 3,
         "closed": "calculatorapp.exe — 计算器"},
    ]
    line = state_line(Ctx(events), events[-1], None)
    assert "just closed: calculatorapp.exe — 计算器 (3 s ago)" in line, line
    w = StateWatch(settle_s=2, min_gap_s=5)
    w.feed({"type": "focus", "app": "explorer.exe", "title": "glance-try", "ts": T0})
    assert w.tick(T0 + 3).startswith("now: explorer.exe")
    w.feed({"type": "focus", "app": "calculatorapp.exe", "title": "计算器", "ts": T0 + 10})
    assert w.tick(T0 + 12).startswith("now: calculatorapp.exe")
    w.feed({"type": "focus", "app": "explorer.exe", "title": "glance-try", "ts": T0 + 20, "closed": "calculatorapp.exe — 计算器"})
    assert w.tick(T0 + 23) == "closed: calculatorapp.exe — 计算器 | now: explorer.exe — glance-try (was calculatorapp.exe)"
    # 关掉的是对话框，前台回到原来的窗口（和上次推送时一样）：照样说关掉了
    w.feed({"type": "focus", "app": "explorer.exe", "title": "另存为", "ts": T0 + 30})
    w.feed({"type": "focus", "app": "explorer.exe", "title": "glance-try", "ts": T0 + 30.5, "closed": "explorer.exe — 另存为"})
    assert w.tick(T0 + 33) == "closed: explorer.exe — 另存为"


def test_new_app_is_not_held_back_by_other_changes():
    """换了程序以后，走走停停一直没稳住：最多等两倍 settle_s 就先说换了程序，走动稳住了再说。"""
    w = StateWatch(settle_s=2, min_gap_s=5)
    w.feed({"type": "focus", "app": "game.exe", "title": "G", "ts": T0})
    told = []
    for i in range(1, 60):  # 每 1 秒走、停一次，到第 10 秒为止，最后在走
        t = T0 + i * 0.25
        if i % 4 == 0 and i <= 40:
            w.feed({"type": "motion", "kind": "move_start" if i % 8 == 0 else "move_stop", "direction": "forward", "ts": t})
        text = w.tick(t)
        if text:
            told.append((t - T0, text))
    assert told == [(4.0, "now: game.exe — G"), (12.0, "moving: forward")], told


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
