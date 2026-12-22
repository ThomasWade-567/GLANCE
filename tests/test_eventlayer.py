"""事件层的测试：四道工序都是纯函数式的，不需要屏幕（v0.4 PR 4）。

运行：python -m pytest tests/test_eventlayer.py
"""

import json
import tempfile
import textwrap
from pathlib import Path

import pytest

from glance.eventlayer import EventLayer, Table
from glance.events import Emitter, LifecycleEvent, TextEvent
from glance.model_plugin import parse_triggers
from glance.plugins import Dispatcher, PluginEntry
from glance.replay import replay

T0 = 1797231600.0


def text(t, ts, source="core:ocr", **kw):
    return {"schema": 1, "type": "text", "ts": T0 + ts, "source": source, "priority": "normal", "text": t, **kw}


def icon(state, ts, name="coin", bbox=(10, 10, 20, 20)):
    return {"schema": 1, "type": "icon", "ts": T0 + ts, "source": "core:icon", "priority": "normal",
            "name": name, "pack": "p", "state": state, "bbox": list(bbox), "screen": 1, "text": f"{name} {state}"}


def run(layer, events, until=None, step=0.1):
    """依次送进事件，每个事件后按它的 ts tick 一次；最后 tick 到 until。返回发出的事件。"""
    out = []
    for e in events:
        out += layer.push(e)
        out += layer.tick(e["ts"])
    if until is not None:
        now = events[-1]["ts"] if events else T0
        while now < T0 + until:
            now += step
            out += layer.tick(now)
    return out


# ---- 设置的查找 ----

def test_table_lookup_order():
    t = Table({"text": 1, "rule:*": 2, "rule:farm.*": 3, "rule:farm.energy": 4})
    assert t.get({"type": "text", "source": "core:ocr"}) == 1
    assert t.get({"type": "rule", "source": "rule:other.x"}) == 2
    assert t.get({"type": "rule", "source": "rule:farm.hp"}) == 3  # 长的前缀优先
    assert t.get({"type": "rule", "source": "rule:farm.energy"}) == 4  # 完整 source 最优先
    assert t.get({"type": "icon", "source": "core:icon"}, 0) == 0


def test_config_errors():
    assert EventLayer.from_config({}).digest_s == 0  # 不写 event_layer：不发 digest
    assert EventLayer.from_config({"event_layer": {}}).digest_s == 30
    for bad in ({"priority": {"text": "urgent"}}, {"merge_s": {"text": -1}}, {"stable_ms": []},
                {"digest_s": "30"}, {"debounce": {}}, []):
        with pytest.raises(ValueError):
            EventLayer.from_config({"event_layer": bad})


# ---- 去重 ----

def test_default_dedupe_is_v03_text_rule():
    """默认：OCR 的同一行字（忽略空白）60 秒内只报一次；一直看得到就一直不报。插件发的 text 不管。"""
    layer = EventLayer.from_config({})
    out = run(layer, [text("Hello world", 0), text("Hello  world", 30), text("Hello world", 80),
                      text("Hello world", 141), text("Hello world", 5, source="my_plugin"),
                      text("Hello world", 6, source="my_plugin")])
    assert [(e["source"], e["ts"] - T0) for e in out] == [("core:ocr", 0), ("core:ocr", 141), ("my_plugin", 5), ("my_plugin", 6)]
    assert layer.dropped == 2


def test_dedupe_without_text_uses_fields():
    layer = EventLayer(dedupe_s={"icon": 10})
    out = run(layer, [icon("appear", 0), icon("appear", 1, bbox=(50, 50, 20, 20)), icon("gone", 2), icon("appear", 12)])
    # 位置不算内容：第二个 appear 是重复的；gone 不一样，照发
    assert [(e["state"], e["ts"] - T0) for e in out] == [("appear", 0), ("gone", 2), ("appear", 12)]


# ---- 防抖 ----

def test_debounce_waits_and_drops_flaps():
    layer = EventLayer(stable_ms={"icon": 300})
    assert run(layer, [icon("appear", 0)], until=0.2) == []  # 还没稳定
    out = layer.tick(T0 + 0.5)
    assert [e["state"] for e in out] == ["appear"] and out[0]["ts"] == T0  # ts 是状态开始的时刻
    # 1.0 消失、1.1 又出现：没稳定的变化，两条都不发
    out = run(layer, [icon("gone", 1.0), icon("appear", 1.1)], until=2.0)
    assert out == []
    out = run(layer, [icon("gone", 3.0)], until=4.0)
    assert [e["state"] for e in out] == ["gone"]


def test_debounce_keeps_latest_state():
    layer = EventLayer(stable_ms={"rule": 200})
    ev = lambda v, ts: {"type": "rule", "source": "rule:p.hp", "name": "hp", "pack": "p", "value": v,
                        "text": f"hp {v}", "bbox": [0, 0, 1, 1], "ts": T0 + ts, "priority": "normal"}
    out = run(layer, [ev(90, 0), ev(80, 0.05), ev(70, 0.1)], until=1)
    assert [e["value"] for e in out] == [70]


# ---- 合并 ----

def test_merge_same_source():
    layer = EventLayer(merge_s={"core:ocr": 2})
    events = [text(f"line {i}", i * 0.1) for i in range(12)] + [text("other", 0.5, source="core:x")]
    out = run(layer, events, until=3)
    merged = [e for e in out if e["source"] == "core:ocr"]
    assert len(merged) == 1
    m = merged[0]
    assert m["count"] == 12 and m["items"] == [f"line {i}" for i in range(10)]
    assert m["text"].startswith("line 0 / line 1") and m["ts"] == T0
    assert [e["text"] for e in out if e["source"] == "core:x"] == ["other"]  # 别的 source 不受影响


def test_merge_single_event_unchanged_and_flush():
    layer = EventLayer(merge_s={"text": 5})
    assert run(layer, [text("only", 0)]) == []
    out = layer.flush(T0 + 1)  # 退出时把攒着的发出去
    assert len(out) == 1 and "count" not in out[0] and out[0]["text"] == "only"


# ---- 优先级和 digest ----

def test_priority_rewrite_and_digest():
    layer = EventLayer.from_config({"event_layer": {
        "priority": {"text": "low", "rule:farm.*": "high"}, "digest_s": 30}})
    rule = {"type": "rule", "source": "rule:farm.energy_low", "name": "energy_low", "text": "体力不到 20%",
            "ts": T0 + 1, "priority": "normal"}
    stats = {"type": "stats", "source": "core:stats", "ts": T0 + 2, "priority": "low", "fps": 2}
    out = run(layer, [text("a", 0), rule, stats, text("b", 3)])
    assert [e["priority"] for e in out] == ["low", "high", "low", "low"]  # low 事件照常发出
    out = layer.tick(T0 + 31)
    assert len(out) == 1
    d = out[0]
    assert d["type"] == "digest" and d["priority"] == "normal" and d["source"] == "core:eventlayer"
    assert d["count"] == 2 and d["items"] == ["a", "b"] and d["types"] == {"text": 2}  # stats 没有 text，不进摘要
    assert layer.tick(T0 + 62) == []  # 这段时间没有 low 事件：不发空的 digest


def test_lifecycle_passes_through():
    layer = EventLayer(dedupe_s={"lifecycle": 60}, stable_ms={"lifecycle": 500}, merge_s={"lifecycle": 5})
    ev = {"type": "lifecycle", "state": "start", "ts": T0, "source": "core", "priority": "normal"}
    assert len(layer.push(dict(ev))) == 1 and len(layer.push(dict(ev))) == 1


# ---- 接到 Emitter、插件、回放 ----

def test_emitter_numbers_after_layer():
    got = []
    emit = Emitter(got.append, EventLayer())
    for _ in range(3):
        emit(TextEvent(ts=T0, text="same line", screen=1, bbox=[0, 0, 1, 1], region="center"))
    emit(LifecycleEvent(state="stop", ts=T0))
    assert [(e["type"], e["seq"]) for e in got] == [("text", 1), ("lifecycle", 2)]  # 被拦下的不占序号


def test_emitter_tick_releases_debounced():
    got = []
    emit = Emitter(got.append, EventLayer(stable_ms={"icon": 300}))
    emit(icon("appear", 0))
    emit.tick(T0 + 0.1)
    assert got == []
    emit.tick(T0 + 0.4)
    assert [e["seq"] for e in got] == [1]


def test_min_priority_plugin():
    tmp = tempfile.TemporaryDirectory()
    d = Path(tmp.name)
    (d / "picky.py").write_text(textwrap.dedent("""
        PLUGIN = {"name": "picky", "min_priority": "high"}
        got = []
        def on_event(event):
            got.append(event["type"] + ":" + event["priority"])
    """), encoding="utf-8")
    disp = Dispatcher()
    disp.load([d], [PluginEntry("picky")])
    for kind, prio in (("text", "normal"), ("rule", "high"), ("text", "low"), ("digest", "normal")):
        disp.publish({"type": kind, "priority": prio, "ts": T0})
    disp.shutdown()
    assert disp.runners[0].module.got == ["rule:high", "digest:normal"]
    tmp.cleanup()


def test_model_trigger_priority():
    t = parse_triggers([{"on": "rule", "priority": "high", "prompt": "x"}])[0]
    assert t.matches({"type": "rule", "priority": "high"})
    assert not t.matches({"type": "rule", "priority": "normal"})
    assert parse_triggers([{"on": "rule", "priority": "normal", "prompt": "x"}])[0].matches({"type": "rule"})  # 旧记录没有 priority = normal
    with pytest.raises(ValueError):
        parse_triggers([{"on": "rule", "priority": "urgent", "prompt": "x"}])


def test_replay_through_layer_compares_counts():
    """验收：同一段记录，开和不开事件层时送到「只看 high」的模型触发规则的事件数。"""
    lines = [text(f"消息 {i}", i, seq=i + 1) for i in range(20)]
    lines.append({"schema": 1, "type": "rule", "seq": 21, "ts": T0 + 20, "source": "rule:farm.energy_low",
                  "name": "energy_low", "text": "体力不到 20%", "priority": "normal"})
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "rec.jsonl"
        path.write_text("\n".join(json.dumps(e, ensure_ascii=False) for e in lines), encoding="utf-8")
        trigger = parse_triggers([{"on": ["text", "rule"], "priority": "high", "prompt": "x"}])[0]

        def play(config):
            disp, got = Dispatcher(), []
            disp.publish = got.append
            emit = Emitter(disp.publish, EventLayer.from_config(config), keep_seq="event_layer" not in config)
            assert replay(path, disp, emit=emit) == 21
            return got

        plain = play({})
        layered = play({"event_layer": {"priority": {"text": "low", "rule:farm.*": "high"},
                                        "merge_s": {"core:ocr": 5}, "digest_s": 30}})
    assert sum(map(trigger.matches, plain)) == 0
    assert sum(map(trigger.matches, layered)) == 1
    assert [e["seq"] for e in plain] == list(range(1, 22))  # 不开：原样，序号不变
    merged = [e for e in layered if e["type"] == "text"]
    assert [e["count"] for e in merged] == [5, 5, 5, 5]
    assert [e["seq"] for e in layered] == list(range(1, len(layered) + 1))  # 开了事件层：重新编号
    assert [e["type"] for e in layered if e["type"] == "digest"] == ["digest"]


def test_replaying_processed_record_no_double_digest():
    """回放一份开着事件层录下的记录：原有的 digest 丢掉重新生成，合并过的不再合并。"""
    config = {"event_layer": {"priority": {"text": "low"}, "merge_s": {"core:ocr": 2}, "digest_s": 15}}
    first = EventLayer.from_config(config)
    recorded = run(first, [text(f"line {i}", i * 0.5) for i in range(40)], until=40)
    recorded += first.flush(T0 + 40)
    again = EventLayer.from_config(config)
    out = run(again, [dict(e) for e in recorded], until=40) + again.flush(T0 + 40)
    kinds = lambda evs: [e["type"] for e in evs]
    assert kinds(out).count("digest") == kinds(recorded).count("digest")
    assert [e.get("count") for e in out if e["type"] == "text"] == [e.get("count") for e in recorded if e["type"] == "text"]
