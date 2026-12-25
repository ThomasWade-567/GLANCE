"""插件加载器和分发器的测试（不需要 Windows，也不需要屏幕）。

运行：python -m tests.test_plugins
"""

import logging
import tempfile
import textwrap
import time
from pathlib import Path

from glance.plugins import DEFAULT_PLUGINS, Dispatcher, PluginEntry, parse_config

logging.getLogger("glance").setLevel(logging.CRITICAL)  # 测试里故意出错，不要刷屏


def make_plugins(files: dict[str, str]):
    """在临时文件夹里写插件文件，返回 (临时文件夹对象, 文件夹路径)。"""
    tmp = tempfile.TemporaryDirectory()
    d = Path(tmp.name)
    for name, code in files.items():
        (d / f"{name}.py").write_text(textwrap.dedent(code), encoding="utf-8")
    return tmp, d


def start(files, entries, timeout=2.0):
    tmp, d = make_plugins(files)
    disp = Dispatcher()
    emitted = []
    disp.emit = lambda e: emitted.append(e.to_dict())
    disp.load([d], entries, timeout=timeout)
    return tmp, disp, emitted


def wait_until(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


RECORDER = textwrap.dedent("""
    got = []
    opts = {}
    stopped = []
    def setup(ctx):
        opts.update(ctx.options)
    def on_event(event):
        got.append(event)
        event["text"] = "changed by plugin"
    def shutdown():
        stopped.append(True)
""")


def test_parse_config_defaults():
    dirs, entries = parse_config({}, Path("/cfg"))
    assert dirs == [Path("/cfg/plugins").resolve()]
    assert [e.name for e in entries] == [p["name"] for p in DEFAULT_PLUGINS]


def test_parse_config_values():
    dirs, entries = parse_config({
        "plugin_dirs": ["my", "/abs"],
        "plugins": [
            {"name": "a", "options": {"k": 1}},
            {"name": "b", "enabled": False, "max_errors": 3},
            "坏的一项",
        ],
    }, Path("/cfg"))
    assert dirs == [Path("/cfg/my").resolve(), Path("/abs").resolve()]
    assert [(e.name, e.enabled, e.options, e.max_errors) for e in entries] == [
        ("a", True, {"k": 1}, 10), ("b", False, {}, 3)]


def test_events_options_copies_shutdown():
    tmp, disp, _ = start(
        {"rec": RECORDER, "rec2": RECORDER + "\nPLUGIN = {'name': 'R2', 'events': ['focus']}\n"},
        [PluginEntry("rec", options={"x": 1}), PluginEntry("rec2"),
         PluginEntry("off", enabled=False), PluginEntry("builtin:console"), PluginEntry("missing")],
    )
    with tmp:
        assert [r.name for r in disp.runners] == ["rec", "rec2"]
        rec, rec2 = (r.module for r in disp.runners)
        event = {"type": "text", "text": "hi"}
        disp.publish(event)
        disp.publish({"type": "focus", "app": "a.exe"})
        disp.shutdown()
        assert rec.opts == {"x": 1}
        assert [e["type"] for e in rec.got] == ["text", "focus"]
        assert [e["type"] for e in rec2.got] == ["focus"]  # 只订阅了 focus
        assert event["text"] == "hi"  # 插件改的是自己的拷贝
        assert rec.stopped == [True] and rec2.stopped == [True]


def test_bad_plugins_skipped():
    tmp, disp, _ = start({
        "no_handler": "x = 1\n",
        "syntax": "def on_event(:\n",
        "setup_fails": "def setup(ctx): raise RuntimeError('boom')\ndef on_event(e): pass\n",
        "setup_slow": "import time\ndef setup(ctx): time.sleep(5)\ndef on_event(e): pass\n",
        "ok": "def on_event(e): pass\n",
    }, [PluginEntry(n) for n in ("no_handler", "syntax", "setup_fails", "setup_slow", "ok")], timeout=0.3)
    with tmp:
        assert [r.name for r in disp.runners] == ["ok"]
        disp.shutdown()


def test_auto_disable_after_errors():
    code = """
        calls = []
        def on_event(e):
            calls.append(e)
            if e.get("fail"):
                raise ValueError("bad")
    """
    tmp, disp, emitted = start({"flaky": code}, [PluginEntry("flaky", max_errors=3)])
    with tmp:
        runner = disp.runners[0]
        # 出错两次后成功一次，计数清零，不会被禁用
        for fail in (True, True, False, True, True):
            disp.publish({"type": "text", "fail": fail})
        assert wait_until(lambda: len(runner.module.calls) == 5)
        assert not runner.disabled
        disp.publish({"type": "text", "fail": True})  # 连续第 3 次
        assert wait_until(lambda: runner.disabled)
        disp.publish({"type": "text"})  # 触发主线程发出 lifecycle 事件；已禁用的插件不再收
        disp.shutdown()
        assert len(runner.module.calls) == 6
        assert [(e["type"], e["state"]) for e in emitted] == [("lifecycle", "plugin_disabled")]
        assert "flaky" in emitted[0]["detail"]


def test_slow_plugin_drops_oldest_without_blocking():
    code = """
        import threading
        gate = threading.Event()
        got = []
        def on_event(e):
            gate.wait()
            got.append(e["n"])
    """
    tmp, disp, _ = start({"slow": code}, [PluginEntry("slow", queue_size=3)])
    with tmp:
        runner = disp.runners[0]
        disp.publish({"type": "text", "n": 0})
        assert wait_until(lambda: not runner._queue)  # 第 0 个已被取走，插件卡在 on_event 里
        t = time.monotonic()
        for n in range(1, 11):
            disp.publish({"type": "text", "n": n})
        assert time.monotonic() - t < 0.5  # 主循环没被卡住
        runner.module.gate.set()
        disp.shutdown()
        assert runner.dropped == 7
        assert runner.module.got == [0, 8, 9, 10]  # 留下的是最新的 3 个



ECHO = textwrap.dedent("""
    PLUGIN = {"events": ["text", "frame_change"]}
    got = []
    ctx_box = []
    def setup(ctx):
        ctx_box.append(ctx)
    def on_event(event):
        got.append(event)
        ctx = ctx_box[0]
        if event["type"] == "text":
            ctx.emit("text", text="echo " + event["text"], screen=1, bbox=[0, 0, 1, 1], region="center")
""")
LISTENER = textwrap.dedent("""
    got = []
    def on_event(event):
        got.append(event)
""")


def test_ctx_emit_source_not_sent_back():
    from glance.events import Emitter

    tmp, d = make_plugins({"echo": ECHO, "listen": LISTENER})
    disp = Dispatcher()
    disp.emit = Emitter(disp.publish)
    disp.load([d], [PluginEntry("echo"), PluginEntry("listen")], timeout=2.0)
    echo, listen = (r.module for r in disp.runners)
    disp.emit({"schema": 1, "type": "text", "ts": time.time(), "frame": 1, "text": "hi"})
    disp.emit({"schema": 1, "type": "frame_change", "ts": time.time(), "frame": 1, "bbox": [0, 0, 1, 1]})
    assert wait_until(lambda: len(listen.got) == 2)
    time.sleep(0.1)
    disp.shutdown()
    # echo 收到原始 text 和 frame_change（它订阅了），没收到自己发的 echo
    assert [e["type"] for e in echo.got] == ["text", "frame_change"]
    # listen 不写 events：收到 text 和 echo，收不到 frame_change（要明确订阅）
    assert [e.get("text") for e in listen.got] == ["hi", "echo hi"]
    echoed = listen.got[1]
    assert echoed["source"] == "echo" and echoed["seq"] == 3 and echoed["schema"] == 1
    assert echoed["modality"] == "screen" and echoed["priority"] == "normal"  # v0.4：自动补上
    assert disp.wants_type("frame_change") and not disp.wants_type("icon")
    tmp.cleanup()


def test_recent_and_now_follow_bus_time():
    disp = Dispatcher()
    for i, ts in enumerate([1000.0, 1100.0, 1350.0, 1390.0]):
        disp.publish({"schema": 1, "type": "text", "ts": ts, "text": str(i)})
    disp.publish({"schema": 1, "type": "focus", "ts": 1400.0})
    assert disp.now() == 1400.0  # 回放：现在 = 最新事件的时间
    assert [e["text"] for e in disp.recent("text", 60)] == ["2", "3"]
    # 只保留 5 分钟：1000 那条已经丢了
    assert [e["text"] for e in disp.recent("text", 10000)] == ["1", "2", "3"]
    disp.recent("text", 60)[0]["text"] = "改了"
    assert disp.recent("text", 60)[0]["text"] == "2"  # 返回的是拷贝
    disp.live = True
    assert abs(disp.now() - time.time()) < 1


def test_emit_from_priority_and_location():
    disp = Dispatcher()
    got = []
    disp.emit = got.append
    disp.emit_from("p", "x", {"bbox": [1, 2, 3, 4], "screen": 1, "priority": "high"})
    disp.emit_from("p", "y", {"priority": "urgent"})  # 不认识的优先级当 normal
    a, b = got
    assert a["priority"] == "high" and a["location"] == {"space": "screen", "screen": 1, "bbox": [1, 2, 3, 4]}
    assert b["priority"] == "normal" and "location" not in b


def test_grab_none_without_grabber():
    from glance.plugins import PluginContext

    ctx = PluginContext("x", {}, logging.getLogger("x"), Dispatcher())
    assert ctx.grab() is None and ctx.scene() is None

def test_turn_a_builtin_on_and_off_while_running():
    class Plugin:
        PLUGIN = {"events": ["focus", "lifecycle"]}

        def __init__(self, options):
            self.options, self.got, self.stopped = options, [], False
            made.append(self)

        def on_event(self, event):
            self.got.append((event["type"], event.get("app")))

        def shutdown(self):
            self.stopped = True

    made, disp, builtins = [], Dispatcher(), {"builtin:x": Plugin}
    entries = [PluginEntry("builtin:x", enabled=False, options={"k": 1})]
    for e in ({"type": "lifecycle", "state": "start"}, {"type": "focus", "app": "old.exe"}, {"type": "focus", "app": "a.exe"}):
        disp.publish(e)
    assert disp.turn("builtin:x", True, entries, builtins) and disp.turn("builtin:x", True, entries, builtins)
    disp.publish({"type": "focus", "app": "b.exe"})
    assert wait_until(lambda: len(made[0].got) == 3)
    assert made[0].got == [("lifecycle", None), ("focus", "a.exe"), ("focus", "b.exe")]  # 先补上开着之前的
    assert made[0].options == {"k": 1} and len(made) == 1 and not entries[0].enabled
    assert disp.turn("builtin:x", False, entries, builtins) and made[0].stopped and not disp.runners
    assert disp.turn("builtin:x", True, [], builtins) and made[1].options == {}
    assert not disp.turn("builtin:nope", True, [], builtins)
    disp.shutdown()


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
