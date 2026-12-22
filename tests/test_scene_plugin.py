"""builtin:scene、glance ask 和 bench --model 小工具的测试：用假的模型请求，不联网，不需要屏幕。

运行：python -m tests.test_scene_plugin
"""

import base64
import json
import logging
import tempfile
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from glance import ask as ask_cli
from glance.bench import config_models
from glance.plugins import Dispatcher, PluginContext
from glance.scene_plugin import ScenePlugin, dedupe, parse_scene
from glance.textout import TextOutput

logging.getLogger("glance").setLevel(logging.CRITICAL)

NOON = datetime(2026, 12, 15, 12, 0, 0).timestamp()


class FakePost:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []

    def __call__(self, url, body, headers, timeout):
        if body.get("messages") == []:  # 后台预先加载模型
            return {}
        self.calls.append(body)
        text = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return {"message": {"content": text}, "prompt_eval_count": 100, "eval_count": 10}


class FakeCtx:
    def __init__(self):
        self.t = NOON
        self.events = []
        self.texts = []
        self.image = np.zeros((90, 160, 3), np.uint8)
        self.grabs = []
        self.log = logging.getLogger("glance.test")

    def now(self):
        return self.t

    def emit(self, type, **fields):
        self.events.append({"type": type, **fields})

    def recent(self, type, seconds):
        return [e for e in self.texts if e["type"] == type]

    def grab(self, bbox=None, screen=None, window_at=None):
        self.grabs.append(screen)
        return None if self.image is None else self.image.copy()


def scene_json(summary, same=False, changes=""):
    return json.dumps({"same": same, "summary": summary, "changes": changes}, ensure_ascii=False)


def make(answers, ctx=None, ask=False, **options):
    tmp = tempfile.TemporaryDirectory()
    post = FakePost(answers)
    p = ScenePlugin({"model": "qwen3.5:27b", **options}, Path(tmp.name), post=post, start_thread=False, ask=ask)
    ctx = ctx or FakeCtx()
    p.setup(ctx)
    p._tmp = tmp
    return p, post, ctx


def no_sleep(seconds):
    pass


def test_first_round_emits_scene():
    p, post, ctx = make([scene_json("在记事本里写待办", changes="打开了记事本")])
    assert p.step(no_sleep) == 0.0
    body = post.calls[0]
    assert body["model"] == "qwen3.5:27b" and body["think"] is False
    assert len(body["messages"][-1]["images"]) == 1  # 4 张图里后 3 张和第 1 张一样，只送 1 张
    assert "上一次的局面：（还没有）" in body["messages"][-1]["content"]
    system = body["messages"][0]
    assert system["role"] == "system" and "只用 JSON 回答" in system["content"]  # 不变的部分放在系统提示词
    assert "只用 JSON 回答" not in body["messages"][-1]["content"]
    assert body["options"]["num_ctx"] == 8192
    ev = ctx.events[0]
    assert ev["type"] == "scene" and ev["summary"] == "在记事本里写待办" and ev["changes"] == "打开了记事本"
    assert ev["input_tokens"] == 100
    assert ev["model"] == "ollama:qwen3.5:27b" and isinstance(ev["latency_ms"], int)
    assert p.latest()["summary"] == "在记事本里写待办"


def test_changing_frames_sent_together():
    ctx = FakeCtx()
    shades = iter([0, 80, 160, 240])

    def grab(bbox=None, screen=None, window_at=None):
        return np.full((90, 160, 3), next(shades), np.uint8)

    ctx.grab = grab
    p, post, _ = make([scene_json("在看视频")], ctx=ctx)
    p.step(no_sleep)
    assert len(post.calls[0]["messages"][-1]["images"]) == 4


def test_idle_slows_down_and_focus_wakes():
    p, post, ctx = make([scene_json("桌面")])
    p.step(no_sleep)
    waits = [p.step(no_sleep) for _ in range(7)]  # 画面不变、没有事件
    assert waits == [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0]
    assert len(post.calls) == 1  # 不动的时候不调用模型
    p.on_event({"type": "focus", "ts": NOON, "app": "chrome.exe", "title": "新闻", "screen": 2})
    assert p._wake.is_set() and p.app == "chrome.exe"
    assert p.step(no_sleep) == 0.0  # 有事件：马上看一轮（画面没变也带上现在这一帧）
    assert post.calls[1]["messages"][0] == post.calls[0]["messages"][0]  # 系统提示词每轮一字不差
    prompt = post.calls[1]["messages"][-1]["content"]
    assert "切换到 chrome.exe：新闻" in prompt and "上一次的局面：桌面" in prompt
    assert len(post.calls[1]["messages"][-1]["images"]) == 1
    assert ctx.grabs[-1] == 2  # 截前台窗口所在的屏幕
    assert p.idle == 0.0


def test_same_scene_not_emitted():
    p, post, ctx = make([scene_json("写代码"), scene_json("写代码", same=True), scene_json("写代码")])
    p.step(no_sleep)
    for i in range(2):
        p.on_event({"type": "text", "ts": NOON, "text": f"第{i}行", "app": "code.exe"})
        p.step(no_sleep)
    assert [e["type"] for e in ctx.events] == ["scene"]  # same=true 和一模一样的描述都不再发


def test_parse_scene_bad_json():
    # 代码块包着、字幕里的引号没转义：仍然取出 summary 和 changes，不把整段原文当局面
    text = '```json\n{"same": false, "summary": "在看动漫，字幕是"人们总会聚到他身边"", "changes": "换到第 7 集"}\n```'
    assert parse_scene(text) == (False, '在看动漫，字幕是"人们总会聚到他身边"', "换到第 7 集")
    cut = '```json\n{"same": true, "summary": "在看动漫'  # 被截断
    assert parse_scene(cut) == (True, "在看动漫", "")
    ok = '```json\n{"same": true, "summary": "看动漫", "changes": ""}\n```'
    assert parse_scene(ok) == (True, "看动漫", "")


def test_parse_scene_fallback():
    assert parse_scene('好的：{"same": false, "summary": "A", "changes": "B"}') == (False, "A", "B")
    assert parse_scene("不是 JSON\n的回答") == (False, "不是 JSON 的回答", "")
    assert parse_scene('{"same": true}') == (False, '{"same": true}', "")


def test_budget_keeps_events_for_later():
    p, post, ctx = make([scene_json("A")], tier="free", max_daily_calls=1)
    p.step(no_sleep)
    p.on_event({"type": "text", "ts": NOON, "text": "新文字", "app": "x.exe"})
    assert p.step(no_sleep) == 1.0
    assert len(post.calls) == 1 and len(p._events) == 1
    assert ctx.events[-1]["state"] == "model_budget_reached"


def test_replay_without_frames_uses_events():
    ctx = FakeCtx()
    ctx.image = None  # 回放时 ctx.grab 返回 None
    p, post, _ = make([scene_json("在聊天")], ctx=ctx)
    assert p.step(no_sleep) == 1.0  # 没画面、没事件
    p.on_event({"type": "text", "ts": NOON, "text": "你好", "app": "qq.exe"})
    p.step(no_sleep)
    assert "images" not in post.calls[0]["messages"][-1] and ctx.events[0]["summary"] == "在聊天"


def test_ask_uses_scene_and_emits_model_event():
    p, post, ctx = make([scene_json("在记事本里写待办"), "你在写 v0.3 的计划。"])
    p.step(no_sleep)
    ctx.texts = [{"type": "text", "ts": NOON, "text": "整理 v0.3 计划", "app": "notepad.exe"}]
    out = p.ask("我现在在做什么？")
    assert out == {"answer": "你在写 v0.3 的计划。"}
    prompt = post.calls[1]["messages"][-1]["content"]
    assert "简短地回答用户的问题" in post.calls[1]["messages"][0]["content"]
    assert "- 在记事本里写待办" in prompt and "notepad.exe：整理 v0.3 计划" in prompt and "我现在在做什么？" in prompt
    assert len(post.calls[1]["messages"][-1]["images"]) == 1
    ev = ctx.events[-1]
    assert ev["type"] == "model" and ev["trigger"] == "ask" and ev["question"] == "我现在在做什么？"
    lines = []
    out = TextOutput(console=False)
    out._write = lines.append
    out({**ev, "ts": NOON})
    out({**ctx.events[0], "ts": NOON})
    assert lines == ["[12:00:00] 提问：我现在在做什么？", "[12:00:00] 模型（ask）：你在写 v0.3 的计划。",
                     "[12:00:00] 局面：在记事本里写待办"]
    assert p.ask("  ") == {"error": "问题是空的"}


def test_ask_over_localhost():
    p, post, ctx = make(["屏幕上是记事本。"], ask=True)
    info = json.loads(p.ask_file.read_text(encoding="utf-8"))
    assert info["port"] > 0 and len(info["token"]) == 32
    out = ask_cli.ask("屏幕上有什么", p.ask_file.parent, timeout=10)
    assert out == {"answer": "屏幕上是记事本。"}
    # 口令不对：拒绝
    bad = p.ask_file.parent / "bad"
    bad.mkdir()
    (bad / "glance-ask.json").write_text(json.dumps({**info, "token": "x"}), encoding="utf-8")
    assert "error" in ask_cli.ask("hi", bad, timeout=10)
    p.shutdown()
    assert not p.ask_file.exists()  # 退出时删掉
    assert "没在运行" in ask_cli.ask("hi", p.ask_file.parent, timeout=10)["error"]


def test_ctx_scene_reads_latest_scene_event():
    disp = Dispatcher()
    ctx = PluginContext("x", {}, logging.getLogger("x"), disp)
    assert ctx.scene() is None
    disp.publish({"schema": 1, "type": "scene", "ts": NOON, "summary": "A", "app": "", "changes": ""})
    disp.publish({"schema": 1, "type": "text", "ts": NOON, "text": "t"})
    got = ctx.scene()
    assert got["summary"] == "A"
    got["summary"] = "改了"
    assert ctx.scene()["summary"] == "A"


def test_config_models_for_bench():
    cfg = {"plugins": [
        {"name": "builtin:console"},
        {"name": "builtin:scene", "options": {"model": "qwen3.5:27b"}},
        {"name": "builtin:model", "options": {"model": "qwen3.5:27b", "triggers": []}},
        {"name": "builtin:model", "options": {}},
    ]}
    assert [m["model"] for m in config_models(cfg)] == ["qwen3.5:27b", "qwen3.5:4b"]



class UnloadPost(FakePost):
    def __call__(self, url, body, headers, timeout):
        if body.get("keep_alive") == 0:
            self.unloaded = getattr(self, "unloaded", []) + [body["model"]]
            return {}
        return super().__call__(url, body, headers, timeout)


def make_game(answers, game):
    tmp = tempfile.TemporaryDirectory()
    post = UnloadPost(answers)
    p = ScenePlugin({"model": "qwen3.5:27b", "game": game}, Path(tmp.name), post=post, start_thread=False, ask=False)
    ctx = FakeCtx()
    p.setup(ctx)
    p._tmp = tmp
    return p, post, ctx


def test_game_mode_slow_uses_small_model_and_waits():
    p, post, ctx = make_game([scene_json("在方块游戏里挖矿")], {"apps": ["Game.exe"], "model": "qwen3.5:4b", "every_s": 45})
    p.on_event({"type": "focus", "app": "game.exe", "screen": 1, "priority": "normal"})
    p.step(no_sleep)
    assert [c["model"] for c in post.calls] == ["qwen3.5:4b"] and post.unloaded == ["qwen3.5:27b"]  # 让出显存
    assert ctx.events[-1]["model"] == "ollama:qwen3.5:4b"
    ctx.image = np.full((90, 160, 3), 200, np.uint8)  # 画面变了，但还没到 45 秒
    wait = p.step(no_sleep)
    assert len(post.calls) == 1 and 40 < wait <= 45, wait
    p.last_call -= 46
    p.step(no_sleep)
    assert len(post.calls) == 2
    p.on_event({"type": "focus", "app": "explorer.exe", "screen": 1, "priority": "normal"})  # 离开游戏：恢复大模型
    ctx.image = np.full((90, 160, 3), 50, np.uint8)
    p.step(no_sleep)
    assert post.calls[-1]["model"] == "qwen3.5:27b"


def test_game_mode_off_calls_no_model():
    p, post, ctx = make_game([scene_json("x")], {"apps": ["shooter.exe"], "mode": "off"})
    p.on_event({"type": "focus", "app": "shooter.exe", "screen": 1, "priority": "normal"})
    p.on_event({"type": "motion", "kind": "turn", "text": "视角向左转约 90°", "app": "shooter.exe", "priority": "normal"})
    for _ in range(3):
        p.step(no_sleep)
    assert post.calls == [] and post.unloaded == ["qwen3.5:27b"] and ctx.events == []


def test_scene_sees_motion_events():
    p, post, ctx = make([scene_json("在游戏里转身")])
    p.on_event({"type": "motion", "kind": "turn", "text": "视角向左转约 90°", "app": "game.exe", "priority": "normal"})
    p.step(no_sleep)
    assert "视角向左转约 90°" in post.calls[0]["messages"][-1]["content"]


def test_same_events_merged():
    p, post, ctx = make([scene_json("在聊天")])
    for t in ["你好", "在吗", "你好", "你好"]:
        p.on_event({"type": "text", "ts": NOON, "text": t, "app": "qq.exe"})
    p.step(no_sleep)
    prompt = post.calls[0]["messages"][-1]["content"]
    assert prompt.count("你好") == 1 and "文字（qq.exe）：你好（×3）" in prompt
    assert prompt.index("在吗") < prompt.index("你好")  # 放在最后一次出现的位置
    assert dedupe([str(i) for i in range(50)]) == [str(i) for i in range(10, 50)]  # 只留最新的 40 条


def test_image_side():
    ctx = FakeCtx()
    ctx.image = np.zeros((1440, 2560, 3), np.uint8)
    p, post, _ = make([scene_json("桌面")], ctx=ctx)
    p.step(no_sleep)
    jpg = base64.b64decode(post.calls[0]["messages"][-1]["images"][0])
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (576, 1024)  # 默认和以前一样
    p2, post2, _ = make([scene_json("桌面")], ctx=ctx, image_side=768)  # 想省的话可以调小
    p2.step(no_sleep)
    jpg = base64.b64decode(post2.calls[0]["messages"][-1]["images"][0])
    assert cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR).shape[:2] == (432, 768)


def test_game_mode_bad_option():
    try:
        make_game(["x"], {"apps": ["a.exe"], "mode": "fast"})
    except ValueError:
        return
    raise AssertionError("mode fast should be rejected")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
