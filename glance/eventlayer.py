"""事件层（v0.4）：所有事件交给插件之前先经过这里。

四道工序，按顺序：
1. 优先级：按配置改写 priority（high / normal / low）。
2. 去重：同一个 source、同样的内容，在 dedupe_s 秒内只发一次（一直能看到就一直不发）。
   v0.3 的「OCR 文字 60 秒去重」就是这里的默认设置 {"core:ocr": 60}。
3. 防抖：stable_ms 毫秒内同一样东西又变了，就只发最后的状态；变回原样则都不发。
4. 合并：同一个 source、同一类事件在 merge_s 秒内的多条合成一条，带 count 和 items。

另外，配置了 event_layer 时，每 digest_s 秒把这段时间带 text 的 low 事件打包成一个 digest 事件。
low 事件本身照常发给插件；digest 是给只想看摘要的插件（PLUGIN 里写 "min_priority"）。

配置（glance-config.json，全部可选）：
  "event_layer": {
    "priority":  {"text": "low", "rule:farm.energy_low": "high"},
    "dedupe_s":  {"core:ocr": 60},
    "stable_ms": {"icon": 300},
    "merge_s":   {"core:ocr": 2},
    "digest_s":  30
  }
键可以是事件类型，也可以是 source；source 支持末尾 *（如 "rule:farm.*"）。
同一个事件能对上好几个键时：完整的 source > 带 * 的 source（越长越优先）> 事件类型。

时间都用事件自己的 ts（截到画面的时刻）和调用方传进来的 now，所以回放时结果和实时一样。
这个类本身不加锁，由 events.Emitter 在锁里调用。
"""

import json
from typing import Any

from .events import PRIORITIES, SCHEMA
from .i18n import tr

DEFAULT_DEDUPE = {"core:ocr": 60.0}  # 和 v0.3 一样：OCR 读到的同一行字 60 秒内只报一次
DEFAULT_DIGEST_S = 30.0
DIGEST_ITEMS = 20  # digest 里最多列出几条
MERGE_ITEMS = 10  # 合并后的事件里最多列出几条
SOURCE = "core:eventlayer"
# 这些事件只会被改写优先级，不去重、不防抖、不合并
PASS_THROUGH = {"lifecycle", "digest"}
# 判断「内容是否相同」时不看的字段（每次都不一样，或者只是位置/置信度）
VOLATILE = {"seq", "ts", "frame", "bbox", "location", "region", "screen", "confidence", "score",
            "latency_ms", "cost_usd", "priority"}


def _norm(text: str) -> str:
    """去掉所有空白，避免换行排版不同被当成不同的字（v0.3 的做法）。"""
    return "".join(str(text).split())


def _rank(priority) -> int:
    """high = 0，normal = 1，low = 2；没写或写错按 normal。"""
    return PRIORITIES.index(priority) if priority in PRIORITIES else 1


def at_least(event: dict, minimum: str) -> bool:
    """事件的 priority 是否达到 minimum（high > normal > low）。"""
    return _rank(event.get("priority")) <= _rank(minimum)


class Table:
    """一项设置：键（事件类型或 source，source 可以末尾带 *）-> 值。"""

    def __init__(self, items: dict | None = None):
        self.exact: dict[str, Any] = {}
        self.prefix: list[tuple[str, Any]] = []
        for key, value in (items or {}).items():
            if key.endswith("*"):
                self.prefix.append((key[:-1], value))
            else:
                self.exact[key] = value
        self.prefix.sort(key=lambda kv: -len(kv[0]))  # 长的先比

    def __bool__(self) -> bool:
        return bool(self.exact or self.prefix)

    def get(self, event: dict, default=None):
        source = str(event.get("source") or "")
        if source in self.exact:
            return self.exact[source]
        for start, value in self.prefix:
            if source.startswith(start):
                return value
        return self.exact.get(event.get("type"), default)


def _content(event: dict) -> str:
    """去重用的「关键内容」：有 text 就是 text（去掉空白），否则是其余不常变的字段。"""
    if isinstance(event.get("text"), str):
        return _norm(event["text"])
    rest = {k: v for k, v in event.items() if k not in VOLATILE}
    return json.dumps(rest, sort_keys=True, ensure_ascii=False, default=str)


def _identity(event: dict) -> tuple:
    """防抖用：哪些事件说的是「同一样东西」。有 name 的（图标、规则）按名字和位置，其他按文字。"""
    if event.get("name") is not None:
        bbox = event.get("bbox")
        return (event.get("type"), event.get("source"), event.get("pack"), event.get("name"),
                tuple(bbox) if isinstance(bbox, list) else None)
    return (event.get("type"), event.get("source"), _content(event))


def _state(event: dict) -> tuple:
    """防抖用：这样东西现在是什么状态。"""
    return (event.get("state"), event.get("hit"), event.get("value"), event.get("read_text"),
            _norm(event.get("text", "")) if event.get("name") is not None else None)


def _summary(event: dict) -> str:
    return str(event.get("text") or event.get("name") or event.get("type") or "?")


class EventLayer:
    def __init__(self, priority: dict | None = None, dedupe_s: dict | None = None, stable_ms: dict | None = None,
                 merge_s: dict | None = None, digest_s: float = 0):
        self.priority = Table(priority)
        self.dedupe = Table(DEFAULT_DEDUPE | (dedupe_s or {}))
        self.stable = Table(stable_ms)
        self.merge = Table(merge_s)
        self.digest_s = float(digest_s)
        self._seen: dict[tuple, float] = {}  # 去重：(source, type, 内容) -> 最近一次看到的 ts
        self._pending: dict[tuple, tuple[dict, float, float]] = {}  # 防抖：身份 -> (事件, 开始时刻, 要稳定几秒)
        self._sent_state: dict[tuple, tuple] = {}  # 防抖：身份 -> 最近发出去的状态
        self._merging: dict[tuple, tuple[list[dict], float]] = {}  # 合并：(source, type) -> (事件们, 截止时刻)
        self._low: list[dict] = []  # 这一轮 digest 收集到的 low 事件
        self._digest_from: float | None = None
        self.dropped = 0  # 去重和防抖拦下的事件数

    @classmethod
    def from_config(cls, config: dict) -> "EventLayer":
        """读 glance-config.json 里的 event_layer。没写时只有 v0.3 的文字去重，不发 digest。写错抛 ValueError。"""
        raw = config.get("event_layer")
        if raw is None:
            return cls()
        if not isinstance(raw, dict):
            raise ValueError(tr("glance-config.json 里的 event_layer 必须是 {…} 这样的对象",
                                "event_layer in glance-config.json must be an object like {…}"))
        unknown = set(raw) - {"priority", "dedupe_s", "stable_ms", "merge_s", "digest_s"}
        if unknown:
            raise ValueError(tr("event_layer 里有不认识的设置：{k}", "Unknown setting in event_layer: {k}",
                                k=", ".join(sorted(unknown))))
        tables = {}
        for name in ("priority", "dedupe_s", "stable_ms", "merge_s"):
            table = raw.get(name, {})
            if not isinstance(table, dict):
                raise ValueError(tr("event_layer.{n} 必须是 {{\"键\": 值}} 这样的对象", "event_layer.{n} must be an object like {{\"key\": value}}", n=name))
            for key, value in table.items():
                if name == "priority":
                    ok = value in PRIORITIES
                else:
                    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
                if not ok:
                    want = "high / normal / low" if name == "priority" else tr("0 或更大的数", "a number of 0 or more")
                    raise ValueError(tr("event_layer.{n} 里 {k!r} 的值必须是 {w}，现在是 {v!r}",
                                        "event_layer.{n}: the value of {k!r} must be {w}, not {v!r}", n=name, k=key, w=want, v=value))
            tables[name] = table
        digest = raw.get("digest_s", DEFAULT_DIGEST_S)
        if not isinstance(digest, (int, float)) or isinstance(digest, bool) or digest < 0:
            raise ValueError(tr("event_layer.digest_s 必须是 0 或更大的数（0 = 不发 digest），现在是 {v!r}",
                                "event_layer.digest_s must be a number of 0 or more (0 = no digest), not {v!r}", v=digest))
        return cls(tables["priority"], tables["dedupe_s"], tables["stable_ms"], tables["merge_s"], digest)

    # ---- 入口 ----

    def push(self, event: dict) -> list[dict]:
        """进来一个事件（dict，会被改写），返回现在就该发出去的事件（可能是 0 条）。"""
        ts = event.get("ts")
        ts = float(ts) if isinstance(ts, (int, float)) else 0.0
        new = self.priority.get(event)
        if new is not None:
            event["priority"] = new
        if event.get("type") == "digest" and event.get("source") == SOURCE and self.digest_s > 0:
            # 回放一份已经经过事件层的记录：里面原有的 digest 丢掉，这里会重新生成，免得每段出两份
            self.dropped += 1
            return []
        if event.get("type") in PASS_THROUGH:
            return self._out(event, ts)
        if not self._first_time(event, ts):
            self.dropped += 1
            return []
        stable = self.stable.get(event, 0) / 1000
        if stable > 0:
            out = self._release(ts)  # 先把已经稳定的放出去，再看这一条，顺序才和实时一样
            self._hold(event, ts, stable)
            return out
        return self._merge(event, ts)

    def tick(self, now: float) -> list[dict]:
        """时间到了的东西：防抖稳定了的、合并窗口结束的、该发的 digest。主循环每 0.2 秒调用一次。"""
        out = self._release(now)
        for key, (events, until) in list(self._merging.items()):
            if now >= until:
                del self._merging[key]
                out += self._out(self._merged(events), now)
        if self.digest_s > 0:
            if self._digest_from is None:
                self._digest_from = now
            elif now - self._digest_from >= self.digest_s:
                out += self._make_digest(now)
        return out

    def _release(self, now: float) -> list[dict]:
        """防抖：已经稳定够久的事件放出去（进入合并）。"""
        out = []
        for ident, (event, since, stable) in list(self._pending.items()):
            if now - since >= stable:
                del self._pending[ident]
                self._sent_state[ident] = _state(event)
                out += self._merge(event, now)
        return out

    def flush(self, now: float) -> list[dict]:
        """退出或回放结束时：发出所有合并中的事件和最后一个 digest。还没稳定的防抖事件丢掉。"""
        self.dropped += len(self._pending)
        self._pending.clear()
        out = []
        for events, _ in self._merging.values():
            out += self._out(self._merged(events), now)
        self._merging.clear()
        if self.digest_s > 0:
            out += self._make_digest(now)
        return out

    # ---- 各道工序 ----

    def _first_time(self, event: dict, ts: float) -> bool:
        window = self.dedupe.get(event, 0)
        if window <= 0:
            return True
        key = (event.get("source"), event.get("type"), _content(event))
        last = self._seen.get(key)
        self._seen[key] = ts if last is None else max(last, ts)
        if len(self._seen) > 1000:  # 清理太久没见的，防止无限变大
            longest = max([*self.dedupe.exact.values(), *(v for _, v in self.dedupe.prefix)], default=0)
            cutoff = ts - longest
            self._seen = {k: t for k, t in self._seen.items() if t >= cutoff}
        return last is None or ts - last >= window

    def _hold(self, event: dict, ts: float, stable: float) -> None:
        ident = _identity(event)
        if ident in self._sent_state and self._sent_state[ident] == _state(event):
            # 又变回了上次发出去的状态：中间那次变化没稳定，两条都不发
            if ident in self._pending:
                self.dropped += 1
                del self._pending[ident]
            self.dropped += 1
            return
        if ident in self._pending:
            self.dropped += 1  # 被更新的状态顶掉了
        self._pending[ident] = (event, ts, stable)

    def _merge(self, event: dict, now: float) -> list[dict]:
        window = self.merge.get(event, 0)
        if window <= 0 or "count" in event:  # 已经合并过的（回放处理过的记录）不再合并
            return self._out(event, now)
        key = (event.get("source"), event.get("type"))
        ts = event.get("ts")
        start = float(ts) if isinstance(ts, (int, float)) else now
        out = []
        if key in self._merging and start >= self._merging[key][1]:  # 上一个合并窗口已经结束
            out = self._out(self._merged(self._merging.pop(key)[0]), now)
        if key in self._merging:
            self._merging[key][0].append(event)
        else:
            self._merging[key] = ([event], start + window)
        return out

    @staticmethod
    def _merged(events: list[dict]) -> dict:
        """多条合成一条：字段取第一条的，加 count 和 items，text 改成前几条连起来。"""
        if len(events) == 1:
            return events[0]
        first = dict(events[0])
        first.pop("seq", None)  # 合成出来的是新事件，另编序号
        items = [_summary(e) for e in events[:MERGE_ITEMS]]
        first["count"] = len(events)
        first["items"] = items
        more = len(events) - len(items)
        first["text"] = " / ".join(items) + (tr("（还有 {n} 条）", " (+{n} more)", n=more) if more else "")
        first["priority"] = PRIORITIES[min(_rank(e.get("priority")) for e in events)]  # 取其中最高的
        return first

    def _out(self, event: dict, now: float) -> list[dict]:
        if self.digest_s > 0 and event.get("priority") == "low" and isinstance(event.get("text"), str) \
                and event.get("type") not in PASS_THROUGH:
            self._low.append(event)
        return [event]

    def _make_digest(self, now: float) -> list[dict]:
        since = self._digest_from if self._digest_from is not None else now
        self._digest_from = now
        events, self._low = self._low, []
        if not events:
            return []
        items = [_summary(e) for e in events[:DIGEST_ITEMS]]
        counts: dict[str, int] = {}
        for e in events:
            counts[e.get("type", "?")] = counts.get(e.get("type", "?"), 0) + e.get("count", 1)
        more = len(events) - len(items)
        text = tr("最近 {s:g} 秒的次要事件：", "Minor events in the last {s:g} s: ", s=round(now - since)) + \
            tr("；", "; ").join(items) + (tr("（还有 {n} 条）", " (+{n} more)", n=more) if more else "")
        return [{"schema": SCHEMA, "type": "digest", "ts": now, "frame": 0, "source": SOURCE, "modality": "screen",
                 "priority": "normal", "since": since, "count": len(events), "types": counts, "items": items, "text": text}]
