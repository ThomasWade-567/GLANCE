"""图形界面里不依赖窗口的部分：改配置、首页的字、启动和停止看屏幕的进程。不需要 Windows。

运行：python -m tests.test_gui
"""

import io
import json
import os
import re
import sys
import tempfile
import time
from pathlib import Path

from glance import gui, i18n, selection
from glance.__main__ import max_fps
from glance.mcp import McpPlugin
from glance.objects import ObjectsPlugin
from glance.plugins import DEFAULT_PLUGINS
from glance.selection import ALLOW, DENY

# 假的「看屏幕的进程」：说自己开始了、发几个事件，然后等标准输入断开
CHILD = r'''
import json, sys, time
from glance.gui import child_sink, stop_when_closed
gone = stop_when_closed()
send = child_sink(lambda e: None)
print("loading")
send({"type": "lifecycle", "state": "start", "ts": 1})
send({"type": "stats", "cpu": 12.0, "gpu": 3.0, "mem_mb": 900})
send({"type": "text", "app": "notepad.exe", "text": "会议 5 分钟后开始", "ts": 2})
gone.wait(20)
'''


def engine(code: str) -> gui.Engine:
    return gui.Engine([sys.executable, "-c", code], settle_s=0.1)


def until(ok, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if ok():
            return True
        time.sleep(0.02)
    return False


def test_feature_switch_keeps_other_settings():
    config = {"uia": {"replace_ocr": True}, "plugins": [{"name": "builtin:objects", "enabled": False, "options": {"zoom": True}}]}
    for name in ("uia", "objects", "mcp"):
        assert not gui.feature_on(config, name)
        gui.set_feature(config, name, True)
        assert gui.feature_on(config, name)
    assert config["uia"] == {"replace_ocr": True, "enabled": True}
    assert config["plugins"] == [{"name": "builtin:objects", "enabled": True, "options": {"zoom": True}},
                                 {"name": "builtin:mcp", "enabled": True}]
    gui.set_feature(config, "mcp", False)
    assert not gui.feature_on(config, "mcp") and len(config["plugins"]) == 2


def test_log_off_turns_every_log_off_and_defaults_stay_clean():
    config = {}
    assert gui.feature_on(config, "log")  # 没写 plugins 时默认就在写日志
    gui.set_feature(config, "log", False)
    assert not gui.feature_on(config, "log")
    assert [p["name"] for p in config["plugins"]] == ["builtin:console", "builtin:logfile"]
    assert DEFAULT_PLUGINS[1]["enabled"] is True
    config = {"plugins": [{"name": "builtin:logfile"}, {"name": "builtin:logfile", "options": {"format": "jsonl"}}]}
    gui.set_feature(config, "log", False)
    assert not any(p["enabled"] for p in config["plugins"])


def test_push_switch_keeps_tuning_and_ai_access():
    config = {"plugins": [{"name": "builtin:mcp", "enabled": True, "options": {"push": {"settle_s": 9}, "look_back_s": 10}}]}
    assert gui.feature_on(config, gui.PUSH)
    gui.set_feature(config, gui.PUSH, False)
    assert not gui.feature_on(config, gui.PUSH) and not McpPlugin(config["plugins"][0]["options"], Path("x")).push_state
    gui.set_feature(config, gui.PUSH, True)
    assert McpPlugin(config["plugins"][0]["options"], Path("x")).push_state
    assert config["plugins"][0]["options"]["push"]["settle_s"] == 9 and gui.look_back(config) == 10
    config = {"plugins": []}
    gui.set_feature(config, gui.PUSH, True)
    assert gui.feature_on(config, gui.PUSH) and not gui.feature_on(config, "mcp")
    gui.set_feature(config, gui.PUSH, False)
    assert not McpPlugin(config["plugins"][0]["options"], Path("x")).push_state


def test_second_look_switch_keeps_settings_and_object_recognition():
    config = {"plugins": []}
    assert not gui.feature_on(config, gui.SECOND)
    gui.set_feature(config, gui.SECOND, True)
    assert gui.feature_on(config, gui.SECOND) and not gui.feature_on(config, "objects")
    config["plugins"][0]["options"] = {"tiles": 1, "second_look": {"need_mb": 5000}}
    gui.set_feature(config, gui.SECOND, False)
    assert not gui.feature_on(config, gui.SECOND) and ObjectsPlugin(config["plugins"][0]["options"], start_thread=False).second is None
    gui.set_feature(config, gui.SECOND, True)
    assert config["plugins"][0]["options"]["tiles"] == 1 and ObjectsPlugin(config["plugins"][0]["options"], start_thread=False).second.need == 5000


def test_to_front_does_not_stay_on_top():
    calls = []

    class User32:
        def SetWindowPos(self, hwnd, after, x, y, w, h, flags):
            calls.append((hwnd.value, gui.ctypes.c_ssize_t(after.value).value, flags))

        def SetForegroundWindow(self, hwnd):
            calls.append(hwnd.value)

    gui.to_front(7, User32())
    assert calls == [(7, -1, 0x13), (7, -2, 0x13), 7]  # 置顶后马上取消，再要焦点


def test_one_start_file():
    root = Path(gui.__file__).resolve().parents[1]
    # 更新后重启、提示里写到的启动文件都要真的在，而且不再指向旧的 gui.bat
    named = {n for f in (root / "glance").glob("*.py") for n in re.findall(r"[\w-]+\.bat", f.read_text(encoding="utf-8"))}
    assert "start.bat" in named and "gui.bat" not in named
    assert all((root / n).exists() for n in named)
    start = (root / "start.bat").read_text(encoding="utf-8")
    assert 'if "%~1"=="" goto gui' in start  # 双击 = 图形界面
    assert '-m glance %*' in start  # 带参数（--console 等）= 黑窗口
    # 0.6.0 更新完是用 gui.bat 重启的，删掉它旧用户就起不来
    assert 'start.bat" gui' in (root / "gui.bat").read_text(encoding="utf-8")


def test_picking_again_in_the_other_mode_keeps_the_hidden_apps():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        selection.save(selection.Selection(DENY, ["chat.exe"]), path)
        selection.save(selection.Selection(ALLOW, ["game.exe"]), path)
        config = selection.read_config(path)
        assert gui.app_lists(config) == {ALLOW: ["game.exe"], DENY: ["chat.exe"]}


def test_ai_auto_shows_who_is_connected_and_never_changes_the_config():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        config = {"mode": "deny", "apps": ["chat.exe"], "preset": "game", "plugins": [{"name": "builtin:mcp", "enabled": True}]}
        path.write_text(json.dumps(config), encoding="utf-8")
        e = engine(CHILD.replace("gone.wait", 'send({"type": "features", "ai": ["Claude Code"], "on": ["objects"], "ts": 3})\ngone.wait'))
        api = gui.Api(e, path)
        assert (api.state()["auto"], api.state()["ai"]) == (True, [])
        api.toggle()
        assert until(lambda: api.state()["ai"])
        s = api.state()
        assert (s["ai"], s["ai_on"], s["features"]["objects"]) == (["Claude Code"], ["objects"], False)
        assert json.loads(path.read_text(encoding="utf-8")) == config
        assert not any("Claude Code" in r["text"] for r in s["recent"])
        api.toggle()
        assert until(lambda: e.status == gui.OFF) and api.state()["ai"] == []
        s = api.set_auto(False)
        assert s["auto"] is False and s["apps"] == ["chat.exe"] and json.loads(path.read_text(encoding="utf-8"))["ai_auto"] is False
        e.close()


def test_config_file_busy_for_a_moment():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        gui.write_config({"mode": "deny", "apps": ["chat.exe"]}, path)
        real, fails = os.replace, [3]

        def busy(a, b):
            if fails[0]:
                fails[0] -= 1
                raise PermissionError(5, "Access is denied")
            real(a, b)

        try:
            os.replace = busy
            gui.write_config({"mode": "deny", "apps": ["bank.exe"]}, path)
            assert selection.read_config(path)["apps"] == ["bank.exe"]
            fails[0] = 1000
            try:
                gui.write_config({}, path)
                raise AssertionError("should fail")
            except PermissionError:
                pass
        finally:
            os.replace = real
        assert selection.read_config(path)["apps"] == ["bank.exe"]  # 存不进去时原来的还在


def test_unreadable_config_is_not_taken_for_empty():
    class Locked(type(Path())):
        def read_text(self, *a, **k):
            raise PermissionError(5, "Access is denied")

        def exists(self, *a, **k):
            return False

    for read in (selection.read_config, selection.load):
        try:
            read(Locked("glance-config.json"))
            raise AssertionError("should fail")
        except PermissionError:
            pass


def test_switching_mode_keeps_both_lists():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        path.write_text(json.dumps({"mode": "deny", "apps": ["chat.exe"], "language": "zh", "power": "full"}), encoding="utf-8")
        e = engine("")
        api = gui.Api(e, path)
        assert api.set_mode(ALLOW)["apps"] == []
        assert api.flip_app("Game.exe")["apps"] == ["game.exe"]
        s = api.set_mode(DENY)
        assert (s["mode"], s["apps"], s["full"]) == (DENY, ["chat.exe"], True)
        assert api.flip_app("chat.exe")["apps"] == []
        assert api.set_mode(ALLOW)["apps"] == ["game.exe"]
        api.set_full(False)
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert (saved["language"], saved["power"]) == ("zh", "daily")
        assert e.status == gui.OFF  # 没在看的时候改设置，不会自己开始看
        e.close()


def test_close_choice_is_saved_without_restarting():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        path.write_text(json.dumps({"mode": "deny", "apps": ["chat.exe"]}), encoding="utf-8")
        e = engine(CHILD)
        api = gui.Api(e, path)
        assert api.state()["settings"]["on_close"] == gui.TRAY
        api.toggle()
        assert until(lambda: e.status == gui.ON)
        proc = e._proc
        assert api.set_option("on_close", gui.QUIT)["settings"]["on_close"] == gui.QUIT
        time.sleep(0.6)
        assert e._proc is proc and e.status == gui.ON
        assert json.loads(path.read_text(encoding="utf-8"))["apps"] == ["chat.exe"]
        e.close()


def test_options():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        path.write_text(json.dumps({"mode": "deny", "gui": {"theme": "pink"}}), encoding="utf-8")
        e = engine("")
        api = gui.Api(e, path)
        s = api.state()["settings"]
        assert s == {"on_close": "tray", "theme": "system", "check_updates": True, "language": "auto", "max_fps": 60,
                     "look_back": 30, "text_mode": None, "log_days": 0, "autostart": False}  # 写错的 theme 当作默认
        api.set_option("theme", "dark")
        api.set_option("max_fps", 30)
        s = api.set_option("look_back", 0)
        assert (s["settings"]["theme"], s["settings"]["max_fps"], s["settings"]["look_back"]) == ("dark", 30, 0)
        assert not s["features"]["mcp"]  # 改回看时长不会顺手打开 AI 访问
        assert api.set_feature("mcp", True)["settings"]["look_back"] == 0
        try:
            api.set_option("max_fps", 100000)
            raise AssertionError("should fail")
        except ValueError:
            pass
        try:
            assert api.set_option("language", "en")["lang"] == "en"
        finally:
            i18n.set_language("zh")
        e.close()


def test_max_fps_setting():
    assert max_fps({}) == 60 and max_fps({"max_fps": 30}) == 30 and max_fps({"max_fps": 30}, 10) == 10
    for bad in (0, "30", True):
        try:
            max_fps({"max_fps": bad})
            raise AssertionError("should fail")
        except ValueError:
            pass


def test_broken_config_is_reported_not_overwritten():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        path.write_text("{ oops", encoding="utf-8")
        e = engine("")
        api = gui.Api(e, path)
        assert api.state()["status"] == gui.ERROR
        try:
            api.set_full(True)
            raise AssertionError("should fail")
        except ValueError:
            pass
        assert path.read_text(encoding="utf-8") == "{ oops"
        e.close()


def test_first_start_saves_a_choice():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "glance-config.json"
        e = engine(CHILD)
        api = gui.Api(e, path)
        assert api.state()["first"] and api.state()["status"] == gui.OFF
        api.toggle()
        assert until(lambda: e.status == gui.ON)
        assert json.loads(path.read_text(encoding="utf-8"))["mode"] == DENY and not api.state()["first"]
        e.close()


def test_recent_lines():
    r = gui.Recent()
    toggle = {"type": "uia", "app": "systemsettings.exe", "role": "toggle", "name": "蓝牙", "state": "off", "ts": 1}
    r.feed(toggle)
    assert not r.lines  # 第一次读到的开关不说
    r.feed({**toggle, "state": "on"})
    r.feed({"type": "object", "text": "看到：car", "ts": 2})
    r.feed({"type": "uia", "app": "a.exe", "role": "button", "name": "保存", "text": "a.exe 的按钮：保存", "ts": 3})
    r.feed({"type": "object", "text": "看到：car", "ts": 4})
    assert [x["text"] for x in r.lines] == ["看到：car（推测）", "systemsettings：蓝牙 → 开"]


def test_recent_skips_its_own_window():
    r = gui.Recent()
    r.feed({"type": "focus", "app": gui.OWN, "text": f"切换到 {gui.OWN}", "ts": 1})
    assert not r.lines
    closed = f"{gui.OWN} — Glance"
    r.feed({"type": "focus", "app": "a.exe", "closed": closed, "text": f"关掉了 {closed}；切换到 a.exe", "ts": 2})
    assert r.lines[0]["text"] == "切换到 a.exe"


def test_descendants():
    assert gui.descendants({2: 1, 3: 2, 4: 9, 1: 0}, 1) == {1, 2, 3}


def test_engine_start_pause_restart():
    e = engine(CHILD)
    seen = []
    e.on_change = lambda: seen.append(e.status)
    e.start()
    assert until(lambda: e.status == gui.ON and e.recent.lines and e.stats)
    assert e.recent.lines[0]["text"] == "notepad：会议 5 分钟后开始" and gui.load_word(e.stats) == "中等"
    first = e._proc
    e.restart()
    assert until(lambda: e._proc is not None and e._proc is not first and e.status == gui.ON)
    assert first.poll() == 0  # 是自己好好停下的，不是被强行关掉的
    second = e._proc
    e.stop()
    assert until(lambda: e.status == gui.OFF)
    assert second.poll() == 0 and e.stats == {}
    assert seen == [gui.STARTING, gui.ON, gui.STARTING, gui.ON, gui.STOPPING, gui.OFF]
    e.close()


def test_engine_says_why_it_waits_for_a_monitor():
    begin = 'send({"type": "lifecycle", "state": "start", "ts": 1})'
    wait = 'send({"type": "lifecycle", "state": "waiting", "detail": "显示器 2 没有接上", "ts": 1})'
    e = engine(CHILD.replace(begin, wait + "\ntime.sleep(0.5)\n" + begin))
    seen = []
    e.on_change = lambda: seen.append((e.status, e.waiting))
    e.start()
    assert until(lambda: e.status == gui.ON)
    assert seen == [(gui.STARTING, ""), (gui.STARTING, "显示器 2 没有接上"), (gui.ON, "")]
    e.stop()
    assert until(lambda: e.status == gui.OFF)
    e.close()

    e = engine(CHILD.replace(begin, wait + "\ngone.wait(20)\nsys.exit()"))  # 等的时候也能暂停
    e.start()
    assert until(lambda: e.waiting)
    e.stop()
    assert until(lambda: e.status == gui.OFF) and e.waiting == ""
    e.close()


def test_monitor_goes_away_and_comes_back(monkeypatch, tmp_path):
    monkeypatch.setattr(gui, "LOG_DIR", tmp_path)
    monkeypatch.setattr(gui, "RETRY_WAITS", (0.1,))
    begin = 'send({"type": "lifecycle", "state": "start", "ts": 1})'
    f = str(tmp_path / "second")
    first = (f"import os\nif not os.path.exists({f!r}):\n    open({f!r}, 'w').close()\n    {begin}\n    time.sleep(0.5)\n    print('monitors changed', flush=True)\n    os._exit(75)\n"
             'send({"type": "lifecycle", "state": "waiting", "detail": "no monitor 2", "ts": 1})\ntime.sleep(0.5)\n' + begin)
    e = engine(CHILD.replace(begin, first))
    seen = []
    e.on_change = lambda: seen.append((e.status, e.waiting))
    e.start()
    assert until(lambda: (gui.STARTING, "no monitor 2") in seen and e.status == gui.ON)
    assert gui.ERROR not in [s for s, _ in seen] and e.waiting == ""
    e.stop()
    assert until(lambda: e.status == gui.OFF)
    e.close()


def test_engine_reports_a_crash(monkeypatch, tmp_path):
    monkeypatch.setattr(gui, "LOG_DIR", tmp_path)
    e = engine("print('loading'); raise SystemExit('no screen')")
    e.start()
    assert until(lambda: e.status == gui.ERROR)
    assert "no screen" in e.error
    e.close()


def test_child_stops_when_window_is_gone():
    r, w = os.pipe()
    gone = gui.stop_when_closed(r)
    assert not gone.wait(0.1)
    os.close(w)
    assert gone.wait(5)


def test_child_sink_forwards_only_what_the_window_shows():
    out, got = io.StringIO(), []
    sink = gui.child_sink(got.append, out)
    sink({"type": "frame_change"})
    sink({"type": "text", "text": "一\n二"})
    assert len(got) == 2
    assert out.getvalue().count("\n") == 1 and out.getvalue().startswith(gui.MARK)


def test_tray_icons_differ():
    try:
        import PIL  # noqa: F401  随 pystray 装上，只在 Windows 上需要
    except ImportError:
        return
    pics = {s: gui.eye_icon(s).tobytes() for s in (gui.ON, gui.OFF, gui.ERROR)}
    assert len(set(pics.values())) == 3


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
