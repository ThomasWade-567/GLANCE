"""只读 MCP 接口的测试：假的 OCR 和画面，不需要屏幕。本机接口和 stdio 服务器都真的跑一遍。

运行：python -m tests.test_mcp
"""

import base64
import io
import json
import logging
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from glance import mcp
from glance.features import AutoFeatures
from glance.layout import Line
from glance.mcp import McpPlugin, clock

logging.getLogger("glance").setLevel(logging.CRITICAL)

T0 = 1_766_000_000.0
SCREENS = [{"screen": 1, "left": 0, "top": 0, "width": 2560, "height": 1440, "scale": 100}]


class FakeOCR:
    def __init__(self):
        self.calls = 0

    def read(self, img):
        self.calls += 1
        return [Line("保存", 10, 20, 50, 40), Line("Cancel", 100, 20, 160, 40, score=0.6)]


class FakeCtx:
    def __init__(self):
        self.t = T0
        self.events = []
        self.scene_event = None
        self.grabs = []
        self.log = logging.getLogger("glance.test")

    def now(self):
        return self.t

    def emit(self, type, **fields):
        pass

    def recent(self, type, seconds):
        return [e for e in self.events if e["type"] == type and e["ts"] >= self.t - seconds]

    def scene(self):
        return self.scene_event

    def grab(self, bbox=None, screen=None, window_at=None):
        self.grabs.append(bbox or screen)
        return np.zeros((100, 200, 3), np.uint8)


def make(rect=(300, 400, 900, 800), asked=None, start_server=False, log_dir=None, **options):
    ocr = FakeOCR()

    def ask(question, log_dir):
        if asked is not None:
            asked.append(question)
        return {"answer": "在看记事本"}

    p = McpPlugin(options, Path(log_dir or tempfile.mkdtemp()), ocr_factory=lambda: ocr, foreground_rect=lambda: rect,
                  ask=ask, start_server=start_server)
    ctx = FakeCtx()
    p.setup(ctx)
    p.on_event({"type": "lifecycle", "state": "start", "screens": SCREENS, "ts": T0})
    return p, ctx, ocr


def with_features(manual=None, broken=()):
    f = AutoFeatures(manual or {"uia": True})
    m, ctx, _ = make()
    turned, told = [], []
    f.turn = lambda name, on: turned.append((name, on)) or name not in broken
    ctx.emit = lambda type, **e: told.append((e["ai"], e["on"])) if type == "features" else None
    m.features = f
    return m, f, turned, told


def test_features_tool():
    m, _, _ = make()
    assert "off" in m.call("features", {"objects": True}) and "features on" not in m.call("screen_now", {})
    m, f, turned, _ = with_features(broken=("motion",))
    assert "on: text (always), uia\noff: objects, motion" == m.call("features", {})
    assert "off: objects, motion" in m.call("screen_now", {})
    out = m.call("features", {"objects": True, "uia": True, "motion": True})
    assert turned == [("objects", True), ("motion", True)]  # 本来就开着的不动
    assert "on: text (always), uia, objects" in out and "could not change: motion" in out and "load" in out
    assert f.manual == {"uia": True, "objects": False, "motion": False}
    for bad in ({"mcp": True}, {"memory": True}, {"objects": "yes"}):  # 隐私设置碰不到
        try:
            m.call("features", bad)
            raise AssertionError("should fail")
        except ValueError:
            pass
    f.turn = None
    assert "starting" in m.call("features", {"objects": False}) and f.on["objects"]


def test_says_why_nothing_is_seen_without_the_chosen_monitor():
    m, ctx, ocr = make()
    m.on_event({"type": "lifecycle", "state": "waiting", "detail": "x", "ts": T0})
    for name, args in (("screen_now", {}), ("read_screen", {}), ("ask", {"question": "?"}), ("verify", {"text": "a"}), ("look_at", {"x": 1, "y": 1}),
                       ("look_back", {}), ("wait_for", {"text": "a", "timeout_s": 5})):
        assert m.call(name, args) == mcp.NO_MONITOR
    assert ocr.calls == 0 and ctx.grabs == []
    assert m.call("recent_events", {}).startswith(mcp.NO_MONITOR + "\n")
    m.on_event({"type": "lifecycle", "state": "start", "screens": SCREENS, "ts": T0})
    assert "2560x1440" in m.call("screen_now", {}) and mcp.NO_MONITOR not in m.call("recent_events", {})


def test_an_old_picture_is_not_given_as_the_present_while_the_pc_is_locked():
    m, ctx, ocr = make()
    locked = [True]
    m._locked = lambda: locked[0]
    for name, args in (("screen_now", {}), ("read_screen", {}), ("ask", {"question": "?"}), ("verify", {"text": "a"}), ("look_at", {"x": 1, "y": 1}),
                       ("look_back", {}), ("wait_for", {"text": "a", "timeout_s": 5}), ("depth", {}), ("around", {})):
        assert m.call(name, args) == mcp.LOCKED
    assert ocr.calls == 0 and ctx.grabs == []
    assert m.call("around", {"stop": True}) == "it was not running"
    assert m.call("recent_events", {}).startswith(mcp.LOCKED + "\n")
    locked[0] = False
    assert mcp.LOCKED not in m.call("screen_now", {}) and mcp.LOCKED not in m.call("recent_events", {})


def test_wait_says_when_the_pc_was_locked_meanwhile():
    m, _, _ = make()
    answers = [False, True]
    m._locked = lambda: answers.pop(0)
    assert m.call("wait_for", {"types": ["text"], "timeout_s": 0.05}).startswith(mcp.LOCKED + "\n")


def test_features_go_back_when_every_assistant_left():
    m, f, turned, told = with_features()
    m.check_clients()
    assert told == [([], ["uia"])]
    with m.present("a", "Claude\n Code"):
        m.call("features", {"objects": True, "uia": False})
        m._clients["a"]["seen"] = -1e9  # 还在等推送：不算断开
        m.check_clients()
        m.check_clients()
    m.check_clients()  # 刚说完话，也不算
    assert told[1:] == [(["Claude Code"], ["objects"])] and f.on["objects"]
    m._clients["a"]["seen"] = -1e9
    m.check_clients()
    assert told[2:] == [([], ["uia"])] and f.on == f.manual


def test_screen_now():
    p, ctx, _ = make()
    assert "scene: none" in p.screen_now()
    p.on_event({"type": "focus", "app": "notepad.exe", "title": "a.txt", "screen": 1, "ts": T0 - 5})
    p.on_event({"type": "label", "name": "代码", "score": 0.86, "ts": T0 - 3})
    ctx.scene_event = {"summary": "在写代码", "changes": "打开了文件", "ts": T0 - 2}
    ctx.events = [
        {"type": "text", "app": "notepad.exe", "text": "hello", "bbox": [0, 0, 10, 10], "ts": T0 - 1, "priority": "normal"},
        {"type": "text", "app": "x", "text": "old", "bbox": [0, 0, 10, 10], "ts": T0 - 100, "priority": "normal"},
        {"type": "text", "app": "x", "text": "quiet", "bbox": [0, 0, 10, 10], "ts": T0 - 1, "priority": "low"},
    ]
    out = p.screen_now()
    assert "foreground: notepad.exe (screen 1" in out and out.count("a.txt") == 1  # 标题只在状态行里写一次
    assert "screen 1: 2560x1440 at (0,0), scaling 100%" in out
    assert "scene (model guess, may be wrong; 2 s ago): 在写代码 | changes: 打开了文件" in out
    assert "screen label (guess): 代码 (86%" in out
    assert "(5,5) hello" in out and "old" not in out and "quiet" not in out
    assert out.splitlines()[1] == "now: notepad.exe — a.txt | looks like: 代码 (guess 86%) | text: hello (ocr)", out  # 状态行


def test_screen_now_only_foreground_app():
    """screen_now 只列前台程序的事件，别的程序的字说一句省了几条。"""
    p, ctx, _ = make()
    ctx.events = [{"type": "focus", "app": "notepad.exe", "title": "a.txt", "screen": 1, "ts": T0 - 20}]
    p.on_event(ctx.events[0])
    ctx.events += [
        {"type": "text", "app": "notepad.exe", "text": "mine", "bbox": [0, 0, 10, 10], "ts": T0 - 1},
        {"type": "text", "app": "Chrome.exe", "text": "theirs1", "bbox": [0, 0, 10, 10], "ts": T0 - 1},
        {"type": "text", "app": "chrome.exe", "text": "theirs2", "bbox": [0, 0, 10, 10], "ts": T0 - 2},
        {"type": "rule", "name": "r", "text": "rule fired", "ts": T0 - 1},  # 没写程序的照样列
    ]
    retitle = {"type": "focus", "app": "notepad.exe", "title": "b.txt", "screen": 1, "ts": T0 - 3, "retitled": True}
    ctx.events.append(retitle)
    p.on_event(retitle)
    out = p.screen_now()
    assert "mine" in out and "rule fired" in out and "theirs" not in out, out
    assert "(2 from other apps left out" in out
    assert out.splitlines()[1].startswith("now: notepad.exe — b.txt")  # 标题变了，状态行跟着变
    assert "since " + clock(T0 - 20) in out  # 只是改了标题，不算重新到前台


def test_read_screen_window_coordinates_and_filter():
    p, ctx, ocr = make()
    out = p.read_screen()
    assert ctx.grabs == [[300, 400, 600, 400]]
    assert "foreground window at (300,400)-(900,800) (200x100, grab " in out and ", 2 lines" in out
    assert "(330,430) 保存\n" in out and "(430,430) Cancel (60%)" in out  # 没把握的行写出百分比
    out = p.read_screen(contains="cancel")
    assert "1 lines" in out and "保存" not in out
    assert ocr.calls == 2  # OCR 只建一次，调用两次


def test_read_screen_falls_back_to_screen():
    p, ctx, _ = make(rect=None)
    p.on_event({"type": "focus", "app": "a.exe", "screen": 1, "ts": T0})
    out = p.read_screen()
    assert ctx.grabs == [1] and out.startswith("screen 1") and "(30,30) 保存" in out


def test_recent_events_and_ask():
    asked = []
    p, ctx, _ = make(asked=asked)
    ctx.events = [
        {"type": "focus", "app": "chrome.exe", "text": "切换到 chrome.exe", "ts": T0 - 20},
        {"type": "stats", "ts": T0 - 10},
        {"type": "model", "text": "答案", "question": "问题", "ts": T0 - 5},
    ]
    out = p.recent_events(60)
    assert out.startswith("2 events") and "focus: 切换到 chrome.exe" in out and "Q: 问题 A: 答案" in out
    assert p.recent_events(60, ["stats"]).startswith("1 events")
    assert p.ask("现在在做什么") == "model guess (may be wrong; check facts with read_screen): 在看记事本" and asked == ["现在在做什么"]
    assert p.ask(" ") == "the question is empty"


def later(p, delay, *events):
    import threading

    def run():
        time.sleep(delay)
        for e in events:
            p.on_event({"ts": T0, **e})
    threading.Thread(target=run, daemon=True).start()


def test_wait_for_text_types_and_any_change():
    p, ctx, _ = make()
    p.on_event({"type": "text", "text": "完成", "ts": T0})  # 调用之前的不算
    later(p, 0.1, {"type": "text", "app": "a.exe", "text": "正在下载"}, {"type": "text", "app": "b.exe", "text": "下载完成", "bbox": [0, 0, 10, 10]})
    out = p.wait_for(text="完成", app="b.exe", timeout_s=3)
    assert out.startswith("matched after") and "match: [" in out and "b.exe: (5,5) 下载完成" in out
    assert "events while waiting: 2" in out
    later(p, 0.05, {"type": "frame_change", "bbox": [0, 0, 4, 4]}, {"type": "focus", "app": "c.exe", "text": "切换到 c.exe"})
    out = p.wait_for(types=["focus"], timeout_s=3)
    assert "match: " in out and "切换到 c.exe" in out and "events while waiting: 1" in out  # frame_change 不列出
    later(p, 0.05, {"type": "frame_change", "bbox": [0, 0, 4, 4]})
    assert "area 4x4 at (0,0) changed" in p.wait_for(timeout_s=3)


def test_wait_for_ignores_late_results_of_old_frames():
    p, ctx, _ = make()
    ctx.now = lambda: time.time()  # 实时运行：ctx.now() 是现在
    old = time.time() - 3  # OCR 晚了 3 秒才报出调用之前那一帧的文字
    import threading

    def run():
        time.sleep(0.05)
        p.on_event({"type": "text", "text": "旧画面 OK", "ts": old})
        time.sleep(0.05)
        p.on_event({"type": "text", "text": "新画面 OK", "ts": time.time()})
    threading.Thread(target=run, daemon=True).start()
    out = p.wait_for(text="ok", timeout_s=3)
    assert "match: " in out and "新画面 OK" in out and "旧画面" not in out, out


def test_wait_for_timeout_and_still():
    p, ctx, _ = make()
    t = time.monotonic()
    out = p.wait_for(text="never", timeout_s=0.3)
    assert out.startswith("timeout after") and 0.25 < time.monotonic() - t < 2
    # 匹配后画面还在变：等到停稳 0.3 秒
    later(p, 0.05, {"type": "text", "text": "OK"}, {"type": "frame_change", "bbox": [0, 0, 1, 1]})
    later(p, 0.25, {"type": "frame_change", "bbox": [0, 0, 1, 1]})
    t = time.monotonic()
    out = p.wait_for(text="ok", still_s=0.3, timeout_s=5)
    took = time.monotonic() - t
    assert "then still for 0.3 s" in out and 0.5 < took < 2, (out, took)
    # 一直在变：超时也要说明没停稳
    later(p, 0.05, {"type": "text", "text": "OK"})
    for i in range(1, 8):
        later(p, 0.05 + i * 0.1, {"type": "frame_change", "bbox": [0, 0, 1, 1]})
    out = p.wait_for(text="ok", still_s=0.5, timeout_s=0.6)
    assert "didn't stay still" in out, out


def test_http_api_and_stdio_server():
    with tempfile.TemporaryDirectory() as tmp:
        p, ctx, _ = make(start_server=True, log_dir=tmp)
        try:
            info = json.loads((Path(tmp) / mcp.API_FILE).read_text(encoding="utf-8"))
            assert info["port"] > 0 and len(info["token"]) == 32
            text, error = mcp.call_glance(Path(tmp), "read_screen", {"contains": "保存"})
            assert not error and "(330,430) 保存" in text
            text, error = mcp.call_glance(Path(tmp), "nope", {})
            assert error and "unknown tool" in text

            lines = [
                {"jsonrpc": "2.0", "id": "p", "method": "server/discover", "params": {}},
                {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {"protocolVersion": "2025-11-25"}},
                {"jsonrpc": "2.0", "method": "notifications/initialized"},
                {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "ask", "arguments": {"question": "?"}}},
                {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "bad"}},
            ]
            out = io.StringIO()
            mcp.serve(Path(tmp), io.StringIO("\n".join(json.dumps(m) for m in lines) + "\nnot json\n"), out)
            replies = [json.loads(x) for x in out.getvalue().splitlines()]
            assert replies[0]["error"]["code"] == -32601  # 新客户端据此退回 initialize
            assert replies[1]["result"]["protocolVersion"] == "2025-11-25"
            assert replies[1]["result"]["capabilities"]["experimental"] == {"claude/channel": {}}
            assert [t["name"] for t in replies[2]["result"]["tools"]] == ["screen_now", "read_screen", "recent_events", "ask", "wait_for", "verify", "look_at", "look_back", "depth", "around", "watch", "watches", "follow", "search_history", "features"]
            assert replies[3]["result"] == {"content": [{"type": "text", "text": "model guess (may be wrong; check facts with read_screen): 在看记事本"}], "isError": False}
            assert replies[4]["error"]["code"] == -32602
            assert replies[5]["error"]["code"] == -32700
        finally:
            p.shutdown()
        assert not (Path(tmp) / mcp.API_FILE).exists()
        text, error = mcp.call_glance(Path(tmp), "screen_now", {})
        assert error and "not running" in text


def test_state_push_settles_merges_and_rate_limits():
    p, ctx, _ = make(push=True)
    emitted = []
    ctx.emit = lambda type, **f: emitted.append((type, f))

    def ev(dt, **e):
        ctx.t = T0 + dt
        e.setdefault("ts", ctx.t)
        p.on_event(e)

    ev(0, type="focus", app="explorer.exe", title="下载", screen=1)
    p.tick(T0 + 1)
    assert p._push_count == 0  # 还没稳住 2 秒
    p.tick(T0 + 2.1)
    assert p._pushes[-1][1]["text"] == "now: explorer.exe — 下载"
    # 切到游戏，1 秒后出标签：合成一条
    ev(10, type="focus", app="game.exe", title="Block Game", screen=1)
    ev(11, type="label", name="game", score=0.9, app="game.exe")
    p.tick(T0 + 12)
    assert p._push_count == 1
    p.tick(T0 + 13.1)
    assert p._pushes[-1][1]["text"] == "now: game.exe — Block Game (was explorer.exe) | looks like (guess): game"
    # 开始走：离上次不到 5 秒，等到 5 秒
    ev(14, type="motion", kind="move_start", direction="forward", app="game.exe")
    p.tick(T0 + 16.5)
    assert p._push_count == 2
    p.tick(T0 + 18.2)
    assert p._pushes[-1][1]["text"] == "moving: forward"
    # 走了一下又停：停下单独一条；来回切换又回到原样：不推
    ev(30, type="motion", kind="move_stop", direction="forward", app="game.exe")
    ev(31, type="focus", app="chrome.exe", title="x", screen=1)
    ev(31.5, type="focus", app="game.exe", title="Block Game", screen=1)
    p.tick(T0 + 40)
    assert p._pushes[-1][1]["text"] == "stopped moving"
    ev(50, type="focus", app="chrome.exe", title="x", screen=1)
    ev(50.5, type="focus", app="game.exe", title="Block Game", screen=1)
    p.tick(T0 + 60)
    assert p._push_count == 4
    assert [t for t, _ in emitted] == ["state"] * 4 and emitted[0][1]["priority"] == "high"
    # 外部取推送：after 之后的；编号比现有大 = Glance 重开过，马上返回
    out = json.loads(p.changes(2, timeout_s=0))
    assert [e["text"] for e in out["changes"]] == ["moving: forward", "stopped moving"] and out["last"] == 4
    assert json.loads(p.changes(99, timeout_s=5)) == {"last": 4, "changes": [], "watching": 0, "current": "now: game.exe — Block Game | looks like (guess): game"}
    # 把握低的标签不算换了
    ev(70, type="label", name="menu", score=0.51, app="game.exe")
    p.tick(T0 + 80)
    assert p._push_count == 4


def test_state_push_off_and_title_option():
    p = McpPlugin({"push": False}, Path(tempfile.mkdtemp()), start_server=False)
    assert p.watch is None
    p = McpPlugin({"push": {"title": False, "settle_s": 0, "min_gap_s": 0}}, Path(tempfile.mkdtemp()), start_server=False)
    ctx = FakeCtx()
    ctx.emit = lambda type, **f: None
    p.setup(ctx)
    p.on_event({"type": "focus", "app": "chrome.exe", "title": "a", "ts": T0})
    p.on_event({"type": "focus", "app": "chrome.exe", "title": "b", "ts": T0 + 1})
    p.tick(T0 + 2)
    assert [e["text"] for _, e in p._pushes] == ["now: chrome.exe"]  # 标题不算


def test_state_changes_are_not_pushed_unless_asked():
    p, ctx, _ = make()
    emitted = []
    ctx.emit = lambda type, **f: emitted.append(type)
    p.on_event({"type": "focus", "app": "chrome.exe", "title": "a", "ts": T0})
    p.tick(T0 + 3)
    assert emitted == ["state"] and "chrome.exe" in p.wait_for(types=["state"], since_s=10, timeout_s=0.1)  # 事件还在，等得到
    assert json.loads(p.changes(-1)) == {"last": 0, "changes": [], "watching": 0, "current": ""}  # 但不推给 AI


def test_push_loop_sends_channel_notifications():
    with tempfile.TemporaryDirectory() as tmp:
        p, ctx, _ = make(start_server=True, log_dir=tmp, push=True)
        ctx.emit = lambda type, **f: None
        try:
            sent, stop = [], __import__("threading").Event()
            t = __import__("threading").Thread(target=mcp.push_loop, args=(Path(tmp), sent.append, stop, 1.0, 0.1), daemon=True)
            t.start()
            time.sleep(0.3)  # 先拿到现在的编号（还不知道前台：不发 current）
            p.on_event({"type": "focus", "app": "notepad.exe", "title": None, "ts": ctx.t})
            p.tick(ctx.t + 3)
            for _ in range(50):
                if sent:
                    break
                time.sleep(0.05)
            stop.set()
            assert sent and sent[0]["method"] == "notifications/claude/channel"
            assert sent[0]["params"]["content"] == "now: notepad.exe" and sent[0]["params"]["meta"]["kind"] == "state"
            assert "id" not in sent[0]
            # 新连上的客户端先收到现在的状态
            sent2, stop2 = [], __import__("threading").Event()
            t2 = __import__("threading").Thread(target=mcp.push_loop, args=(Path(tmp), sent2.append, stop2, 1.0, 0.1), daemon=True)
            t2.start()
            for _ in range(50):
                if sent2:
                    break
                time.sleep(0.05)
            stop2.set()
            assert sent2[0]["params"]["content"] == "current state: now: notepad.exe"
        finally:
            p.shutdown()



def test_wait_for_since_s_sees_a_change_just_before_the_call():
    p, ctx, _ = make()
    ctx.now = lambda: time.time()
    p.on_event({"type": "focus", "app": "notepad.exe", "retitled": True, "text": "标题变成 hello.txt", "ts": time.time() - 1})
    p.on_event({"type": "text", "text": "很早以前", "ts": time.time() - 10})
    out = p.wait_for(types=["focus"], timeout_s=0.3)
    assert out.startswith("timeout"), out  # 不往回看：漏掉
    out = p.wait_for(types=["focus"], since_s=2, timeout_s=3)
    assert "match: " in out and "hello.txt" in out and "很早以前" not in out, out
    t = time.monotonic()
    out = p.wait_for(types=["focus"], since_s=2, still_s=0.5, timeout_s=3)  # 变化在 1 秒前：早就停稳了
    assert "then still for 0.5 s" in out and time.monotonic() - t < 0.4, out
    assert "hello.txt" in p.call("wait_for", {"types": ["focus"], "since_s": 2, "timeout_s": 1})


def test_read_screen_also_finds_uia_controls():
    p, ctx, _ = make()
    p.on_event({"type": "focus", "app": "CalculatorApp.exe", "screen": 1, "ts": T0 - 30})
    ctx.events = [
        {"type": "uia", "app": "CalculatorApp.exe", "role": "text", "name": "显示为 0", "bbox": [100, 100, 200, 40], "ts": T0 - 20},
        {"type": "uia", "app": "CalculatorApp.exe", "role": "text", "name": "显示为 5,535", "bbox": [100, 100, 200, 40], "ts": T0 - 2},
        {"type": "uia", "app": "CalculatorApp.exe", "role": "button", "name": "等于", "bbox": [0, 0, 10, 10], "ts": T0 - 20},
        {"type": "uia", "app": "chrome.exe", "role": "text", "name": "显示为 别的", "bbox": [0, 0, 10, 10], "ts": T0 - 2},
        {"type": "uia", "app": "CalculatorApp.exe", "role": "toggle", "name": "显示为 开关", "state": "on", "bbox": [0, 0, 10, 10], "ts": T0 - 1},
    ]
    out = p.read_screen(contains="显示为")
    assert "UI controls (UI Automation) matching, 2:" in out, out
    assert "(200,120) text 显示为 5,535 (read 2 s ago)" in out and "显示为 0" not in out  # 同一个位置的旧值不列
    assert "别的" not in out and "toggle 显示为 开关 [on]" in out
    assert "UI controls" not in p.read_screen()  # 不搜字时不列控件


def test_read_screen_lists_icons():
    """没有文字的图标：Windows 说得出名字的用它的，说不出的写模型猜的；contains 也找图标。"""
    from tests.test_ui_icons import draw

    p, ctx, ocr = make()
    ocr.read = lambda img: []
    ctx.grab = lambda **k: draw()
    p.on_event({"type": "focus", "app": "a.exe", "screen": 1, "ts": T0 - 30})
    ctx.events = [{"type": "uia", "app": "a.exe", "role": "button", "name": "新建标签页", "bbox": [304, 404, 32, 32], "ts": T0 - 5},
                  {"type": "uia", "app": "a.exe", "role": "button", "name": "太大的一块", "bbox": [300, 400, 600, 400], "ts": T0 - 5},
                  {"type": "uia", "app": "a.exe", "role": "button", "name": "形状", "bbox": [464, 404, 32, 32], "ts": T0 - 5},
                  {"type": "uia", "app": "a.exe", "role": "button", "name": "看不见的按钮", "bbox": [456, 404, 8, 32], "ts": T0 - 5}]
    pic = draw()
    pic[12:28, 172:176] = pic[12:16, 172:188] = pic[24:28, 180:190] = 60  # 模型不认识的图案
    ctx.grab = lambda **k: pic
    out = p.read_screen()
    line = out.splitlines()[-1]
    assert line.startswith("icons without text") and "新建标签页 (uia; looks like add)" in line and "太大" not in line, out
    assert "(480,420) 形状 (uia" in line and "看不见" not in line, out  # 只有 Windows 说得出名字；什么都没画的不列
    assert "close (guess " in line and "(360,4" in line, out  # 窗口左上角 (300,400) 加上图里的位置
    out = p.read_screen(contains="menu")
    assert "menu (guess" in out and "close" not in out
    assert "icons" not in p.read_screen(contains="没有的东西")
    assert "icons" not in make(icons=False)[0].read_screen()


def test_verify():
    """verify：当场重新看，只用标题、UIA、OCR 当证据；没把握的 OCR 只算 unsure。"""
    p, ctx, _ = make()
    p.on_event({"type": "focus", "app": "SystemSettings.exe", "title": "设置 - 蓝牙", "screen": 1, "ts": T0 - 30})
    ctx.events = [
        {"type": "uia", "app": "SystemSettings.exe", "role": "toggle", "name": "蓝牙", "state": "off", "bbox": [0, 0, 10, 10], "ts": T0 - 9},
        {"type": "uia", "app": "SystemSettings.exe", "role": "toggle", "name": "蓝牙", "state": "on", "bbox": [0, 0, 10, 10], "ts": T0 - 1},
    ]
    out = p.verify("蓝牙", state="on")
    assert out.startswith("'蓝牙' [on]: yes"), out
    assert "(5,5) toggle 蓝牙 [on] (uia, read 1 s ago)" in out and "[off]" not in out  # 同一位置只看最新一次
    assert p.verify("蓝牙", state="off").startswith("'蓝牙' [off]: no (found, but not [off])")
    assert p.verify("保存").startswith("'保存': yes") and "(330,430) 保存 (ocr)" in p.verify("保存")
    assert p.verify("cancel").startswith("'cancel': unsure"), p.verify("cancel")  # OCR 只有 60%
    assert p.verify("设置 - 蓝").startswith("'设置 - 蓝': yes") and "window title: 设置 - 蓝牙" in p.verify("设置 - 蓝")
    assert p.verify("出错了").startswith("'出错了': no (not found)")
    assert p.verify("出错了", gone=True).startswith("'出错了' is gone: yes")
    assert p.verify("保存", gone=True).startswith("'保存' is gone: no (still there)")
    assert p.verify("cancel", gone=True).startswith("'cancel' is gone: unsure")
    assert "checked at" in out and "OCR skipped (states come only" in out  # 问状态不做 OCR（最慢的一步）
    assert "fresh OCR of foreground window" in p.verify("出错了", gone=True)
    assert p.call("verify", {"text": "保存"}).startswith("'保存': yes")
    # 计算器刚打开时前台程序名还是外框 applicationframehost.exe，控件记在 CalculatorApp.exe 下面，也要找得到
    p.on_event({"type": "focus", "app": "ApplicationFrameHost.exe", "title": "计算器", "screen": 1, "ts": T0})
    ctx.events = [{"type": "uia", "app": "CalculatorApp.exe", "role": "text", "name": "显示为 5,535", "bbox": [0, 0, 10, 10], "ts": T0}]
    assert p.verify("5,535").startswith("'5,535': yes"), p.verify("5,535")
    # 测试电脑：拨了开关后位置框挪了 1～13 像素，旧的 [off] 不能再当证据
    p.on_event({"type": "focus", "app": "SystemSettings.exe", "title": "设置", "screen": 1, "ts": T0})
    ctx.events = [
        {"type": "uia", "app": "SystemSettings.exe", "role": "toggle", "name": "蓝牙", "state": "off", "bbox": [1894, 300, 40, 20], "ts": T0 - 34},
        {"type": "uia", "app": "SystemSettings.exe", "role": "toggle", "name": "蓝牙", "state": "on", "bbox": [1882, 300, 40, 20], "ts": T0 - 8},
    ]
    assert p.verify("蓝牙", state="off").startswith("'蓝牙' [off]: no"), p.verify("蓝牙", state="off")
    assert p.verify("蓝牙", state="on").startswith("'蓝牙' [on]: yes")


def test_verify_forgets_switches_of_the_last_page():
    p, ctx, _ = make()
    p.on_event({"type": "focus", "app": "msedge.exe", "title": "B", "screen": 1, "ts": T0 - 30})
    box = {"type": "uia", "app": "msedge.exe", "role": "check_box", "name": "提醒我", "state": "on", "bbox": [0, 0, 10, 10], "ts": T0 - 9}
    ctx.events = [box, {"type": "controls", "app": "msedge.exe", "controls": [{"name": "提醒我", "state": "on"}], "ts": T0 - 9}]
    assert p.verify("提醒我", state="on").startswith("'提醒我' [on]: yes")
    ctx.events.append({"type": "controls", "app": "msedge.exe", "controls": [], "ts": T0 - 5})
    assert p.verify("提醒我", state="on").startswith("'提醒我' [on]: no (not found)")


def test_hidden_text_is_not_said_to_be_missing():
    """隐私模式遮住了验证码：问「482913 在不在」不能说不在。"""
    p, _, ocr = make()
    code = [Line("您的验证码是482913，5分钟内有效。", 10, 20, 300, 40)]
    ocr.read = lambda img: list(code)
    for text in ("760254", "Tide-Lamp"):
        for gone in (False, True):
            out = p.verify(text, gone=gone)
            assert ": unsure (not found)" in out and "privacy mode" in out and "482913" not in out, out
    assert "privacy mode" in p.read_screen("760254")
    assert "unsure" in p.call("verify", {"text": "482913"}) and "482913" not in p.call("verify", {"text": "482913"})
    assert p.verify("图书馆永久关闭").startswith("'图书馆永久关闭': no (not found)")  # 普通的话不会被遮，照常回答
    assert p.verify("5分钟").startswith("'5分钟': yes")
    code[:] = [Line("保存", 10, 20, 50, 40)]
    assert p.verify("760254").startswith("'760254': no (not found)") and "privacy" not in p.read_screen("760254")


class FakeObjects:
    """假的 builtin:objects：裁图里固定的一个框。"""

    def __init__(self, found=(), why=""):
        self.found, self.why, self.sizes = list(found), why, []

    def look_at(self, img):
        self.sizes.append(img.shape[:2])
        return self.found, self.why


def picture(result):
    return cv2.imdecode(np.frombuffer(base64.b64decode(result["image"]), np.uint8), cv2.IMREAD_COLOR)


def test_look_at_crops_enlarges_and_lists_objects():
    p, ctx, _ = make()
    det = FakeObjects([{"name": "car", "score": 0.87, "bbox": [10, 20, 40, 20]}])
    p._objects = lambda: det
    out = p.look_at(1000, 500, 200, 100)
    assert ctx.grabs[-1] == [900, 450, 200, 100] and det.sizes == [(100, 200)]
    assert picture(out).shape[:2] == (400, 800)  # 放大 4 倍
    assert "area 200x100 at (900,450), picture scale 4.00" in out["text"], out["text"]
    assert "objects (detector guess): car 87% at (930,480)" in out["text"], out["text"]
    # 伸出屏幕左上角：坐标从屏幕边上算起
    assert "at (0,0)" in p.look_at(10, 10, 200, 100)["text"]
    # 大的一块缩小
    ctx.grab = lambda bbox=None, **k: np.zeros((1440, 2560, 3), np.uint8)
    assert picture(p.look_at(1280, 720, 2560, 1440)).shape[:2] == (576, 1024)


def test_look_at_without_detector_or_frame():
    p, ctx, _ = make()
    assert "not checked (builtin:objects is off)" in p.look_at(500, 500)["text"]
    p._objects = lambda: FakeObjects(why="the detector is still loading or failed to load")
    assert "still loading" in p.look_at(500, 500)["text"]
    p._objects = lambda: FakeObjects()
    assert "recognized nothing" in p.look_at(500, 500)["text"]

    class Broken:
        def look_at(self, img):
            raise RuntimeError("boom")

    p._objects = Broken
    out = p.look_at(500, 500)
    assert "the detector failed: boom" in out["text"] and out["image"]  # 图照样有
    ctx.grab = lambda **k: None
    assert "outside the screens (2560x1440 at (0,0))" in p.look_at(9000, 500)


def test_look_at_people_only_inside_the_foreground_window():
    p, _, _ = make(rect=(300, 400, 900, 800))
    p._objects = lambda: FakeObjects([{"name": "person", "score": 0.9, "bbox": [90, 40, 20, 40]}])
    assert "person 90%" in p.look_at(600, 600, 200, 100)["text"]
    assert "person" not in p.look_at(1500, 600, 200, 100)["text"]  # 旁边别的窗口
    p.foreground_rect = lambda: None
    assert "person" not in p.look_at(600, 600, 200, 100)["text"]  # 不知道窗口在哪：不报


def test_look_at_picture_reaches_the_assistant():
    with tempfile.TemporaryDirectory() as tmp:
        p, _, _ = make(start_server=True, log_dir=tmp)
        try:
            ask = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "look_at", "arguments": {"x": 500, "y": 500}}}
            result = mcp.handle(ask, Path(tmp))["result"]
            assert [c["type"] for c in result["content"]] == ["text", "image"] and not result["isError"]
            assert result["content"][1]["mimeType"] == "image/jpeg"
            assert base64.b64decode(result["content"][1]["data"])[:2] == b"\xff\xd8"
            ask["params"]["arguments"] = {}
            result = mcp.handle(ask, Path(tmp))["result"]
            assert result["isError"] and len(result["content"]) == 1
        finally:
            p.shutdown()


def back(images, step=1.0, **options):
    """每隔 step 秒换一张画面、留一次；返回 (插件, ctx)，时间停在最后一张。"""
    p, ctx, _ = make()
    p.back_s = options.get("look_back_s", 30.0)
    p.screens = [{"screen": 1, "left": -100, "top": 0, "width": 200, "height": 100}]
    for i, img in enumerate(images):
        ctx.t = T0 + i * step
        ctx.grab = lambda bbox=None, img=img, **k: img.copy()
        p.remember()
    return p, ctx


def shade(v):
    return np.full((100, 200, 3), v, np.uint8)


def test_look_back_keeps_changes_only_and_forgets_old_ones():
    p, ctx = back([shade(10)] * 5 + [shade(50)] * 5)
    assert [t for t, _ in p._back] == [T0, T0 + 5]  # 没变的不留
    assert p._past(T0 + 4.5)[0] == T0 and p._past(T0 + 5)[0] == T0 + 5 and p._past(T0 - 9)[0] == T0
    p, ctx = back([shade(i * 5) for i in range(40)])
    assert p._back[0][0] == T0 + 9 and len(p._back) == 31  # 30 秒，再多留一张开头的样子
    p.shutdown()
    assert not p._back


def test_look_back_sheet():
    p, ctx = back([shade(v) for v in (0, 40, 80, 120, 160, 200)])
    out = p.look_back(5)
    assert "6 different moments" in out["text"] and "1 = 5 s ago" in out["text"] and "6 = 0 s ago" in out["text"], out["text"]
    assert "area 200x100 at (-100,0)" in out["text"]
    pic = picture(out)
    assert pic.shape[:2] == (2 * (256 + mcp.BACK_BAR), 1536)  # 3 列 2 行
    assert [round(float(pic[y, x].mean()) / 40) for y in (150, 430) for x in (250, 760, 1270)] == [0, 1, 2, 3, 4, 5]  # 旧的在前
    same = back([shade(9)] * 4)[0].look_back(3)
    assert "did not change" in same["text"] and picture(same).shape[1] == 800  # 最多放大 4 倍
    # 只看一块：坐标是虚拟桌面的，这块屏幕从 -100 开始
    img = shade(0)
    img[40:60, 10:30] = 255
    part = back([img])[0].look_back(5, (-80, 50, 40, 40))
    assert "area 40x40 at (-100,30)" in part["text"] and picture(part)[mcp.BACK_BAR + 80, 80].mean() > 200, part["text"]
    assert "outside the screens" in p.look_back(5, (900, 50, 40, 40))
    assert "is off" in back([img], look_back_s=0)[0].look_back()


def test_look_at_seconds_ago():
    p, ctx = back([shade(20), shade(220)], step=5)
    p._objects = lambda: FakeObjects([{"name": "person", "score": 0.9, "bbox": [0, 0, 9, 9]}, {"name": "cat", "score": 0.9, "bbox": [0, 0, 9, 9]}])
    p.foreground_rect = lambda: (-100, 0, 100, 100)
    now, then = p.look_at(0, 50, 100, 60), p.look_at(0, 50, 100, 60, seconds_ago=3)
    assert picture(now).mean() > 200 and picture(then).mean() < 40
    assert "person" in now["text"] and "person" not in then["text"] and "cat" in then["text"]  # 以前的画面不报人
    assert "frame from 5 s ago" in then["text"], then["text"]


def test_look_back_arguments_are_checked():
    p, _ = back([shade(1)])
    for name, args in (("look_at", {"x": 1}), ("look_back", {"y": 1})):
        try:
            p.call(name, args)
        except ValueError as e:
            assert "x and y" in str(e)
        else:
            raise AssertionError(name)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)


def test_table_is_given_row_by_row():
    from glance.layout import Line

    cells = [("Rocket", "Financials", "1985"), ("Rockwell Automation", "Industrials", "1903"), ("Roivant", "Health Care", "2014"), ("Rollins, Inc.", "IT", "1948")]
    lines = [Line(t, x, 20 + i * 24, x + 8 * len(t), 40 + i * 24, 0.99) for i, r in enumerate(cells) for x, t in zip((30, 200, 330), r)]
    p, _, ocr = make()
    ocr.read = lambda img: list(lines)
    out = p.read_screen()
    assert ", 4 lines" in out and " | x=" in out and "Rows of a table" in out
    assert [ln.split("Rockwell Automation")[1] for ln in out.splitlines() if "Rockwell" in ln] == [f" | x={300 + 330 - 86} Industrials | x={300 + 346} 1903"]
    assert "Rocket" not in p.read_screen(contains="health") and "Roivant" in p.read_screen(contains="health")  # 搜到一格，给整行

    events = [{"type": "text", "ts": T0, "app": "a.exe", "text": ln.text, "confidence": 0.9, "bbox": [ln.left, ln.top, ln.width, ln.height]} for ln in lines]
    told = mcp.table_events([*events, {**events[0], "ts": T0 + 1, "text": "别的"}])
    assert [e["text"] for e in told] == [" | ".join(r) for r in cells] + ["别的"]
