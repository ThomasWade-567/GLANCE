"""builtin:model 和模型提供方的测试：用假的 HTTP 请求，不联网，不需要 Ollama。

运行：python -m tests.test_model_plugin
"""

import base64
import json
import logging
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np

from glance import providers
from glance.model_plugin import Budget, ModelPlugin, describe_event, parse_triggers, seconds_left_today
from glance.textout import TextOutput

logging.getLogger("glance").setLevel(logging.CRITICAL)

NOON = datetime(2026, 12, 15, 12, 0, 0).timestamp()  # 本地时间中午：今天还剩 12 小时


class FakePost:
    """假的 HTTP：记下每次请求，按 reply 函数返回。"""

    def __init__(self, reply=None):
        self.calls = []
        self.warmups = []
        self.reply = reply or (lambda url, body: {"message": {"content": "好的"}, "prompt_eval_count": 1000,
                                                  "eval_count": 100})

    def __call__(self, url, body, headers, timeout):
        if body.get("messages") == []:  # 启动时后台预先加载模型的请求，单独测
            self.warmups.append((url, body, timeout))
            return {}
        self.calls.append((url, body, headers))
        return self.reply(url, body)


class FakeCtx:
    def __init__(self, now=NOON, image=None):
        self.t = now
        self.events = []
        self.texts = []
        self.image = image
        self.grabs = []
        self.log = logging.getLogger("glance.test")

    def now(self):
        return self.t

    def emit(self, type, **fields):
        self.events.append({"type": type, **fields})

    def recent(self, type, seconds):
        return [e for e in self.texts if e["type"] == type and e["ts"] >= self.t - seconds]

    def grab(self, bbox=None, screen=None, window_at=None):
        self.grabs.append((bbox, screen, window_at))
        return None if self.image is None else self.image.copy()


def text(t, ts=NOON, **kw):
    return {"type": "text", "ts": ts, "text": t, "app": "game.exe", "bbox": [100, 100, 50, 20], "screen": 1, **kw}


def plugin(options, post=None, ctx=None, log_dir=None):
    tmp = None
    if log_dir is None:
        tmp = tempfile.TemporaryDirectory()
        log_dir = Path(tmp.name)
    post = post or FakePost()
    p = ModelPlugin(options, log_dir, post=post)
    ctx = ctx or FakeCtx()
    p.setup(ctx)
    p._tmp = tmp  # 测试结束前别删临时文件夹
    return p, post, ctx


RULE = {"on": "text", "contains": ["失败"], "prompt": "怎么办？"}


def test_ollama_call_and_model_event():
    ctx = FakeCtx(image=np.full((2000, 1000, 3), 128, np.uint8))
    ctx.texts = [text("背包已满", ts=NOON - 5), text("背包已满", ts=NOON - 4), text("很早的事", ts=NOON - 100)]
    p, post, _ = plugin({"triggers": [{**RULE, "image": "window", "context_seconds": 30}]}, ctx=ctx)
    assert p.PLUGIN["events"] == ["text"]
    p.on_event(text("这里没有关键词"))
    assert not post.calls
    p.on_event(text("任务失败了", frame=7))
    url, body, headers = post.calls[0]
    assert url == "http://localhost:11434/api/chat" and body["model"] == "qwen3.5:4b"
    assert body["think"] is False and body["stream"] is False
    msg = body["messages"][0]
    assert "怎么办？" in msg["content"] and "任务失败了" in msg["content"]
    assert msg["content"].count("背包已满") == 1 and "很早的事" not in msg["content"]  # 去重、只要 30 秒内
    jpeg = base64.b64decode(msg["images"][0])
    assert jpeg[:2] == b"\xff\xd8"  # 是 jpg
    assert ctx.grabs == [(None, None, (125, 110))]  # 文字所在的窗口
    ev = ctx.events[0]
    assert ev["type"] == "model" and ev["text"] == "好的" and ev["trigger"] == "规则1" and ev["frame"] == 7
    assert ev["provider"] == "ollama" and ev["cost_usd"] == 0 and "cached" not in ev


def test_local_model_warm_up_and_timeout():
    import time

    timeouts = []
    post = FakePost(lambda url, body: {"message": {"content": "ok"}})
    orig = post.__call__

    class Recording(FakePost):
        def __call__(self, url, body, headers, timeout):
            timeouts.append(timeout)
            return orig(url, body, headers, timeout)

    rec = Recording(post.reply)
    rec.calls, rec.warmups = post.calls, post.warmups
    p, _, ctx = plugin({"triggers": [RULE]}, rec)
    for _ in range(100):
        if post.warmups:
            break
        time.sleep(0.01)
    assert post.warmups[0][1] == {"model": "qwen3.5:4b", "messages": [], "options": {"num_ctx": 8192}}
    p.on_event(text("失败"))
    assert timeouts[-1] == providers.LOCAL_TIMEOUT  # 本机模型默认 120 秒
    p2, _, _ = plugin({"triggers": [RULE], "timeout_s": 5}, rec)
    p2.on_event(text("失败"))
    assert timeouts[-1] == 5


def test_image_resized_to_1024():
    from glance.model_plugin import encode_jpeg
    import cv2

    img = cv2.imdecode(np.frombuffer(encode_jpeg(np.zeros((1440, 2560, 3), np.uint8)), np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (576, 1024, 3)


def test_think_retry_when_unsupported():
    def reply(url, body):
        if "think" in body:
            raise providers.ProviderError('HTTP 400: {"error":"model does not support thinking"}')
        return {"message": {"content": "ok"}}

    p, post, ctx = plugin({"triggers": [RULE]}, FakePost(reply))
    p.on_event(text("失败"))
    assert ["think" in b for _, b, _ in post.calls] == [True, False]
    ctx.t += 60
    p.on_event(text("又失败", ts=ctx.t))
    assert "think" not in post.calls[-1][1]  # 以后不再发 think
    assert [e["text"] for e in ctx.events] == ["ok", "ok"]


def test_cooldown_and_reuse():
    p, post, ctx = plugin({"triggers": [RULE]})
    p.on_event(text("失败A"))
    ctx.t += 5
    p.on_event(text("失败B"))  # 冷却中
    assert len(post.calls) == 1
    ctx.t += 30
    p.on_event(text("失败A", ts=ctx.t))  # 同一段文字：复用回答，不再调用
    assert len(post.calls) == 1
    assert ctx.events[-1]["cached"] is True and ctx.events[-1]["latency_ms"] == 0
    ctx.t += 31
    p.on_event(text("失败B", ts=ctx.t))
    assert len(post.calls) == 2


def test_stale_events_skipped():
    p, post, ctx = plugin({"triggers": [RULE]})
    p.on_event(text("失败", ts=NOON - 11))
    assert not post.calls and p.skipped_stale == 1


def test_icon_trigger_only_on_appear():
    p, post, ctx = plugin({"triggers": [{"on": "icon", "name": "low_hp", "prompt": "提醒我"}]})
    icon = {"type": "icon", "ts": NOON, "name": "low_hp", "pack": "p", "bbox": [0, 0, 5, 5], "screen": 1}
    p.on_event({**icon, "state": "gone"})
    p.on_event({**icon, "name": "other", "state": "appear"})
    assert not post.calls
    p.on_event({**icon, "state": "appear"})
    assert len(post.calls) == 1 and "图标 low_hp 出现了" in post.calls[0][1]["messages"][0]["content"]


def test_small_change_skipped():
    ctx = FakeCtx(image=np.zeros((100, 100, 3), np.uint8))
    p, post, _ = plugin({"triggers": [{"on": "focus", "prompt": "在干嘛", "image": "screen", "cooldown_s": 0}]},
                        ctx=ctx)
    p.on_event({"type": "focus", "ts": NOON, "app": "a.exe", "screen": 1})
    ctx.t += 1
    p.on_event({"type": "focus", "ts": ctx.t, "app": "b.exe", "screen": 1})  # 画面一样：跳过
    assert len(post.calls) == 1
    ctx.image[:50] = 255
    ctx.t += 1
    p.on_event({"type": "focus", "ts": ctx.t, "app": "c.exe", "screen": 1})
    assert len(post.calls) == 2


def test_budget_reached_event_once():
    # 验收：每日上限 0.001 美元。每次 1000 输入 + 100 输出 token，单价 1 / 5 美元每百万 → 每次 0.0015 美元
    opts = {"tier": "paid", "triggers": [{**RULE, "cooldown_s": 0}], "max_daily_cost_usd": 0.001,
            "price_input_per_mtok": 1.0, "price_output_per_mtok": 5.0}
    p, post, ctx = plugin(opts)
    p.on_event(text("失败1"))
    assert ctx.events[0]["cost_usd"] == 0.0015
    for i in range(3):
        ctx.t += 5
        p.on_event(text(f"失败{i + 2}", ts=ctx.t))
    assert len(post.calls) == 1
    reached = [e for e in ctx.events if e.get("state") == "model_budget_reached"]
    assert len(reached) == 1 and reached[0]["type"] == "lifecycle" and "0.001" in reached[0]["detail"]
    line = []
    out = TextOutput(console=False)
    out._write = line.append
    out({**reached[0], "ts": NOON})
    assert "模型暂停" in line[0]


def test_usage_log_reloaded_same_day():
    with tempfile.TemporaryDirectory() as d:
        opts = {"tier": "free", "max_daily_calls": 2, "triggers": [{**RULE, "cooldown_s": 0}]}
        p, post, ctx = plugin(opts, log_dir=Path(d))
        p.on_event(text("失败"))
        lines = (Path(d) / "model-usage.jsonl").read_text(encoding="utf-8").splitlines()
        rec = json.loads(lines[0])
        assert rec["model"] == "ollama:qwen3.5:4b" and rec["ok"] is True and rec["tier"] == "free"
        # 昨天的记录不算
        with open(Path(d) / "model-usage.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({**rec, "ts": NOON - 86400}) + "\n")
        p2, _, _ = plugin(opts, log_dir=Path(d))
        assert p2.main.budget.calls == 1


def test_budget_intervals():
    left = seconds_left_today(NOON)
    assert abs(left - 12 * 3600) < 2
    free = Budget("free", max_daily_calls=101)
    free.record(NOON, 0)
    assert abs(free.interval(NOON) - left / 100) < 1  # 剩下 100 次平均分到剩下的 12 小时
    assert not free.ready(NOON + 100) and free.ready(NOON + 500)
    paid = Budget("paid", price_input_per_mtok=1)  # 默认每天 0.5 美元
    assert paid.max_cost == 0.5 and paid.interval(NOON) == 2.0
    paid.record(NOON, 0.01)
    # 剩余 0.49 美元，平均每次 0.01 → 剩下的 12 小时还能调用 49 次
    assert abs(paid.interval(NOON) - left * 0.01 / 0.49) < 1
    cheap = Budget("paid", price_input_per_mtok=1)
    cheap.record(NOON, 0.000001)
    assert cheap.interval(NOON) == 2.0  # 不短于 min_interval_s
    local = Budget("local")
    local.record(NOON, 0)
    assert local.ready(NOON)
    # 过了 0 点重新开始
    capped = Budget("local", max_daily_calls=1)
    capped.record(NOON, 0)
    assert capped.exhausted(NOON) and not capped.exhausted(NOON + 86400)


def test_cascade_escalates():
    def reply(url, body):
        if "localhost" in url:
            return {"message": {"content": "ESCALATE"}, "prompt_eval_count": 10, "eval_count": 1}
        return {"content": [{"type": "text", "text": "云端的回答"}], "usage": {"input_tokens": 1000, "output_tokens": 100}}

    os.environ["GLANCE_TEST_KEY"] = "sk-test"
    opts = {"triggers": [RULE], "cascade": {"provider": "anthropic", "model": "claude-haiku-5-5",
                                            "api_key_env": "GLANCE_TEST_KEY",
                                            "price_input_per_mtok": 1, "price_output_per_mtok": 5}}
    p, post, ctx = plugin(opts, FakePost(reply))
    p.on_event(text("失败"))
    assert "ESCALATE" in post.calls[0][1]["messages"][0]["content"]
    url, body, headers = post.calls[1]
    assert url == "https://api.anthropic.com/v1/messages" and headers["x-api-key"] == "sk-test"
    assert headers["anthropic-version"] and "ESCALATE" not in body["messages"][0]["content"][0]["text"]
    ev = ctx.events[0]
    assert ev["text"] == "云端的回答" and ev["escalated"] is True and ev["provider"] == "anthropic"
    assert ev["cost_usd"] == 0.0015


def test_openai_body_with_image():
    os.environ["GLANCE_TEST_KEY"] = "sk-test"
    post = FakePost(lambda url, body: {"choices": [{"message": {"content": "hi"}}],
                                       "usage": {"prompt_tokens": 3, "completion_tokens": 2}})
    prov = providers.make({"provider": "openai", "model": "m", "base_url": "https://openrouter.ai/api/v1",
                           "api_key_env": "GLANCE_TEST_KEY"}, post)
    r = prov.chat("看图", b"\xff\xd8jpg")
    url, body, headers = post.calls[0]
    assert url == "https://openrouter.ai/api/v1/chat/completions" and headers["Authorization"] == "Bearer sk-test"
    parts = body["messages"][0]["content"]
    assert parts[0] == {"type": "text", "text": "看图"} and parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert (r.text, r.input_tokens, r.output_tokens) == ("hi", 3, 2)


def test_system_prompt_for_each_provider():
    os.environ["GLANCE_TEST_KEY"] = "sk-test"
    post = FakePost(lambda url, body: {"choices": [{"message": {"content": "hi"}}], "content": [], "message": {}})
    providers.make({"provider": "openai", "model": "m", "base_url": "https://openrouter.ai/api/v1",
                    "api_key_env": "GLANCE_TEST_KEY"}, post).chat("问", system="说明")
    providers.make({"provider": "anthropic", "model": "m", "api_key_env": "GLANCE_TEST_KEY"}, post).chat("问", system="说明")
    providers.make({"provider": "ollama", "model": "m", "num_ctx": 4096}, post).chat("问", system="说明")
    openai, anthropic, ollama = (c[1] for c in post.calls)
    assert openai["messages"][0] == {"role": "system", "content": "说明"} and openai["messages"][1]["content"] == "问"
    assert anthropic["system"] == "说明" and len(anthropic["messages"]) == 1
    assert ollama["messages"][0] == {"role": "system", "content": "说明"} and ollama["options"]["num_ctx"] == 4096
    providers.make({"provider": "ollama", "model": "m"}, post).chat("问")
    assert [m["role"] for m in post.calls[-1][1]["messages"]] == ["user"]  # 没有 system 就不发


def test_config_errors():
    os.environ.pop("GLANCE_MISSING_KEY", None)
    bad = [
        {"triggers": []},
        {"triggers": [{"on": "text"}]},
        {"triggers": [{**RULE, "image": "all"}]},
        {"triggers": [RULE], "provider": "nope"},
        {"triggers": [RULE], "num_ctx": 100},
        {"triggers": [RULE], "tier": "free"},  # 没写 max_daily_calls
        {"triggers": [RULE], "tier": "paid"},  # 没写单价
        {"triggers": [RULE], "provider": "openai", "model": "m", "api_key_env": "GLANCE_MISSING_KEY"},
        # 云端接口不能用 local 档（不受预算限制）
        {"triggers": [RULE], "provider": "openai", "model": "m", "base_url": "http://192.168.1.5:1234/v1"},
    ]
    for opts in bad:
        try:
            ModelPlugin(opts, Path("."), post=FakePost())
        except ValueError:
            continue
        raise AssertionError(f"应该报错：{opts}")
    # LM Studio 在本机：local 档、不需要 Key
    ModelPlugin({"triggers": [RULE], "provider": "openai", "model": "m", "base_url": "http://localhost:1234/v1"},
                Path("."), post=FakePost())


def test_failure_pauses_and_logs_usage():
    def reply(url, body):
        raise providers.ProviderError("连不上 localhost")

    p, post, ctx = plugin({"triggers": [{**RULE, "cooldown_s": 0}]}, FakePost(reply))
    p.on_event(text("失败"))
    ctx.t += 3
    p.on_event(text("又失败", ts=ctx.t))  # 失败后暂停 10 秒
    assert len(post.calls) == 1 and not ctx.events
    assert p.main.budget.calls == 1


def test_model_line_in_console():
    lines = []
    out = TextOutput(console=False)
    out._write = lines.append
    out({"type": "model", "ts": NOON, "text": "**第一行**\n第二行", "trigger": "报错"})
    assert lines == ["[12:00:00] 模型（报错）：第一行 第二行"]


def test_ollama_not_running_hint():
    import urllib.error
    from unittest import mock

    with mock.patch("glance.providers._NO_PROXY.open", side_effect=urllib.error.URLError("refused")):
        try:
            providers._post("http://localhost:11434/api/chat", {}, {}, 1)
        except providers.ProviderError as e:
            assert "Ollama 可能没在运行" in str(e)
        else:
            raise AssertionError("应该报错")


def test_privacy_note():
    p, _, _ = plugin({"triggers": [RULE]})
    assert "只在本机" in p.main.privacy_note(False)
    os.environ["GLANCE_TEST_KEY"] = "k"
    q = ModelPlugin({"triggers": [{**RULE, "image": "screen"}], "provider": "openai", "model": "m", "tier": "free",
                     "max_daily_calls": 10, "api_key_env": "GLANCE_TEST_KEY"}, Path("."), post=FakePost())
    assert q.main.privacy_note(True).endswith("会把屏幕文字和截图发送到 api.openai.com")
    assert parse_triggers([{"on": ["text", "icon"], "prompt": "x", "app": "Game.EXE"}])[0].apps == {"game.exe"}



def test_rule_trigger_hit_filter():
    t = parse_triggers([{"on": "rule", "name": "energy_low", "hit": True, "prompt": "x"}])[0]
    ev = {"type": "rule", "name": "energy_low", "hit": True, "text": "体力不到 20%"}
    assert t.matches(ev) and not t.matches({**ev, "hit": False}) and not t.matches({**ev, "name": "other"})
    assert parse_triggers([{"on": "rule", "prompt": "x"}])[0].matches({**ev, "hit": False})  # 不写 hit：都算
    assert "体力不到 20%" in describe_event(ev)

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("通过", name)
