"""内置插件 builtin:model：满足触发规则时，把屏幕文字（和截图）交给看图/语言模型，回答作为 model 事件发出。

默认关闭。配置示例（glance-config.json 的 plugins 里）：

    {"name": "builtin:model", "enabled": true, "options": {
      "provider": "ollama", "model": "qwen3.5:4b",
      "triggers": [
        {"on": "text", "contains": ["失败", "错误"], "prompt": "屏幕上出了什么问题？一句话告诉我怎么办。",
         "image": "window", "context_seconds": 30}
      ]}}

- 用本机模型时，启动后在后台先把模型读进显存（warm up）。
- 每次调用都在这个插件自己的线程里进行（插件系统保证），模型再慢也不影响截屏和 OCR。
- 档位（tier）控制多久调用一次，见 Budget。花费记录写到 <日志文件夹>/model-usage.jsonl。
- cascade：先问本地模型，它回答 ESCALATE（没把握）时才去问 cascade 里配置的云端模型。

各项参数的说明见 README 的「看图/语言模型」一节。
"""

import json
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from . import providers
from .eventlayer import at_least
from .events import PRIORITIES
from .i18n import tr

TIERS = ("local", "free", "paid")
DEFAULT_MODEL = {"ollama": "qwen3.5:4b"}  # 其他提供方必须自己写 model
COOLDOWN = 30.0  # 每条规则触发后，这么多秒内不再触发
REUSE = 600.0  # 同一段文字/同一个图标这么多秒内再次触发时，直接复用上次的回答
STALE = 10.0  # 事件已经过去这么多秒还没轮到处理（积压了），就跳过
FAIL_PAUSE = 10.0  # 调用失败后，这么多秒内不再调用（比如 Ollama 没开）
MIN_CHANGE = 0.02  # 截图和这条规则上次调用时相比，变化面积小于 2% 就跳过
MAX_SIDE = 1024  # 截图长边缩到这么多像素以内
CONTEXT_LINES = 60  # context_seconds 最多拼进这么多行文字
PAID_DAILY = 0.5  # paid 档默认每天最多花 0.5 美元
MIN_INTERVAL = 2.0  # paid 档两次调用至少隔 2 秒
ESCALATE = "ESCALATE"


def escalate_hint() -> str:
    return tr("\n\n如果只凭这些信息答不好、需要更强的模型，只回答 {e}，不要写别的。",
              "\n\nIf you can't answer well from this alone and need a stronger model, reply only {e} and nothing else.",
              e=ESCALATE)

IMAGES = ("none", "region", "window", "screen")
USAGE_FILE = "model-usage.jsonl"


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts).strftime("%Y-%m-%d")


def seconds_left_today(ts: float) -> float:
    """从 ts 到本地时间的明天 0 点还有多少秒。"""
    now = datetime.fromtimestamp(ts)
    midnight = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max((midnight - now).total_seconds(), 1.0)


class Budget:
    """一个模型的调用频率和每日花费。按本地日期计算，过了 0 点重新开始。

    tier:
      local：上一次调用结束就可以开始下一次
      free： 必须写 max_daily_calls；把当天剩下的次数平均分到剩下的时间里
      paid： 最短间隔 = 今天剩余秒数 × 平均每次花费 ÷ 今天剩余预算，且不短于 min_interval_s
    任何档位写了 max_daily_calls / max_daily_cost_usd 都会检查，到了上限当天就不再调用。
    单价（每百万 token 多少美元）由用户填，代码里不写死任何价格。
    """

    def __init__(self, tier: str = "local", max_daily_calls: int | None = None,
                 max_daily_cost_usd: float | None = None, min_interval_s: float = MIN_INTERVAL,
                 price_input_per_mtok: float = 0.0, price_output_per_mtok: float = 0.0):
        if tier not in TIERS:
            raise ValueError(tr("tier 只能是 {all}，现在是 {t!r}", "tier must be one of {all}, not {t!r}", all=", ".join(TIERS), t=tier))
        if tier == "free" and not max_daily_calls:
            raise ValueError(tr("tier 是 free 时必须写 max_daily_calls（每天最多调用几次）",
                                "tier free needs max_daily_calls (most calls per day)"))
        if tier == "paid" and max_daily_cost_usd is None:
            max_daily_cost_usd = PAID_DAILY
        self.tier = tier
        self.max_calls = max_daily_calls
        self.max_cost = max_daily_cost_usd
        self.min_interval = min_interval_s
        self.price_in = price_input_per_mtok
        self.price_out = price_output_per_mtok
        self.day = ""
        self.calls = 0
        self.spent = 0.0
        self.last_end: float | None = None

    def cost(self, input_tokens: int, output_tokens: int) -> float:
        return (input_tokens * self.price_in + output_tokens * self.price_out) / 1e6

    def _roll(self, now: float) -> None:
        day = _day(now)
        if day != self.day:
            self.day, self.calls, self.spent = day, 0, 0.0

    def exhausted(self, now: float) -> bool:
        self._roll(now)
        if self.max_calls is not None and self.calls >= self.max_calls:
            return True
        return self.max_cost is not None and self.spent >= self.max_cost

    def interval(self, now: float) -> float:
        """现在两次调用至少要隔多少秒（从上一次调用结束算起）。"""
        self._roll(now)
        left = seconds_left_today(now)
        if self.tier == "free":
            return left / max(self.max_calls - self.calls, 1)
        if self.tier == "paid":
            if not self.calls or self.max_cost is None:
                return self.min_interval
            avg = self.spent / self.calls
            remaining = max(self.max_cost - self.spent, 1e-9)
            return max(self.min_interval, left * avg / remaining)
        return 0.0

    def ready(self, now: float) -> bool:
        """现在能不能调用（没到上限，而且离上一次调用够久了）。"""
        if self.exhausted(now):
            return False
        return self.last_end is None or now - self.last_end >= self.interval(now)

    def record(self, now: float, cost: float) -> None:
        """一次调用结束了（成功或失败都算一次）。"""
        self._roll(now)
        self.calls += 1
        self.spent += cost
        self.last_end = now

    def load(self, records: list[dict], now: float) -> None:
        """启动时读回今天的记录（model-usage.jsonl 里这个模型的行）。"""
        self._roll(now)
        for r in records:
            ts = r.get("ts")
            if isinstance(ts, (int, float)) and _day(ts) == self.day:
                self.calls += 1
                self.spent += float(r.get("cost_usd") or 0)
                self.last_end = max(self.last_end or 0, ts)


def make_budget(options: dict, default_tier: str) -> Budget:
    return Budget(
        tier=options.get("tier", default_tier),
        max_daily_calls=options.get("max_daily_calls"),
        max_daily_cost_usd=options.get("max_daily_cost_usd"),
        min_interval_s=float(options.get("min_interval_s", MIN_INTERVAL)),
        price_input_per_mtok=float(options.get("price_input_per_mtok", 0)),
        price_output_per_mtok=float(options.get("price_output_per_mtok", 0)),
    )


def _as_set(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return set(value)


@dataclass
class Trigger:
    """一条触发规则：什么事件、满足什么条件时问模型，问什么。"""

    label: str
    on: set[str]  # 事件类型，如 {"text"}
    prompt: str
    contains: list[str] = field(default_factory=list)  # 文字里包含其中任意一个（不分大小写）
    names: set[str] = field(default_factory=set)  # 图标名
    apps: set[str] = field(default_factory=set)  # 程序名，如 chrome.exe（不分大小写）
    state: str | None = None  # 图标事件：appear / gone；不写 = 只在出现时
    hit: bool | None = None  # 规则事件：true 只在成立时、false 只在不再成立时；不写 = 都算
    priority: str | None = None  # 只看这个级别及以上的事件（high / normal / low）；不写 = 都算
    image: str = "none"  # none / region / window / screen
    context_seconds: float = 0
    cooldown_s: float = COOLDOWN
    last_fired: float = -1e18
    last_thumb: np.ndarray | None = None  # 上次调用时截图的缩略图（判断画面变化够不够大）

    def matches(self, event: dict) -> bool:
        kind = event.get("type")
        if kind not in self.on:
            return False
        if self.contains:
            text = str(event.get("text", "")).lower()
            if not any(word.lower() in text for word in self.contains):
                return False
        if self.names and event.get("name") not in self.names:
            return False
        if self.apps and str(event.get("app", "")).lower() not in self.apps:
            return False
        if kind == "icon" and event.get("state") != (self.state or "appear"):
            return False
        if kind == "rule" and self.hit is not None and event.get("hit") != self.hit:
            return False
        if self.priority is not None and not at_least(event, self.priority):
            return False
        return True


def parse_triggers(items) -> list[Trigger]:
    if not isinstance(items, list) or not items:
        raise ValueError(tr("triggers 必须是至少有一条规则的列表", "triggers must be a list with at least one rule"))
    out = []
    for i, t in enumerate(items, 1):
        if not isinstance(t, dict) or not t.get("on") or not t.get("prompt"):
            raise ValueError(tr("第 {i} 条触发规则必须写 on（事件类型）和 prompt（问模型什么）",
                                "Trigger rule {i} needs on (event type) and prompt (what to ask the model)", i=i))
        priority = t.get("priority")
        if priority is not None and priority not in PRIORITIES:
            raise ValueError(tr("第 {i} 条触发规则的 priority 只能是 high、normal 或 low，现在是 {v!r}",
                                "priority in trigger rule {i} must be high, normal or low, not {v!r}", i=i, v=priority))
        image = t.get("image", "none")
        if image not in IMAGES:
            raise ValueError(tr("第 {i} 条触发规则的 image 只能是 {all}，现在是 {v!r}", "image in trigger rule {i} must be one of {all}, not {v!r}",
                                i=i, all=", ".join(IMAGES), v=image))
        out.append(Trigger(
            label=str(t.get("label") or tr("规则{i}", "rule {i}", i=i)), on=_as_set(t["on"]), prompt=str(t["prompt"]),
            contains=[str(w) for w in _as_set(t.get("contains"))], names=_as_set(t.get("name")),
            apps={a.lower() for a in _as_set(t.get("app"))}, state=t.get("state"), image=image,
            hit=t["hit"] if isinstance(t.get("hit"), bool) else None, priority=priority,
            context_seconds=float(t.get("context_seconds", 0)), cooldown_s=float(t.get("cooldown_s", COOLDOWN)),
        ))
    return out


def describe_event(event: dict) -> str:
    """把触发事件写成一句话放进提示词。"""
    kind = event.get("type")
    app = event.get("app") or ""
    where = f"（{app}）" if app else ""
    if kind == "text":
        return tr("屏幕上出现了文字{w}：{t}", "Text appeared on screen{w}: {t}", w=where, t=event.get("text", ""))
    if kind == "icon":
        if event.get("state") == "appear":
            return tr("图标 {n} 出现了{w}", "Icon {n} appeared{w}", n=event.get("name", ""), w=where)
        return tr("图标 {n} 消失了{w}", "Icon {n} disappeared{w}", n=event.get("name", ""), w=where)
    if kind == "focus":
        title = tr("：{t}", ": {t}", t=event["title"]) if event.get("title") else ""
        return tr("切换到了 {a}", "Switched to {a}", a=app) + title
    if kind == "frame_change":
        return tr("画面的一块区域变了{w}", "An area of the screen changed{w}", w=where)
    if kind == "rule":
        return tr("规则 {n} 报告{w}：{t}", "Rule {n} reported{w}: {t}", n=event.get("name", ""), w=where, t=event.get("text", ""))
    return tr("发生了 {k} 事件{w}", "A {k} event happened{w}", k=kind, w=where)


def reuse_key(trigger: Trigger, event: dict) -> str | None:
    """同样的文字/图标再次触发时复用回答，用这个当钥匙；其他事件不复用。"""
    if event.get("type") == "text":
        return f"{trigger.label}|text|{''.join(str(event.get('text', '')).split())}"
    if event.get("type") == "icon":
        return f"{trigger.label}|icon|{event.get('pack', '')}/{event.get('name', '')}"
    return None


def thumb(pixels: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(pixels, cv2.COLOR_BGR2GRAY) if pixels.ndim == 3 else pixels
    return cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)


def changed_fraction(a: np.ndarray, b: np.ndarray) -> float:
    """两张缩略图里明显不同的像素占多少。"""
    return float(np.count_nonzero(cv2.absdiff(a, b) > 16)) / a.size


def encode_jpeg(pixels: np.ndarray, max_side: int = MAX_SIDE) -> bytes:
    h, w = pixels.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        pixels = cv2.resize(pixels, (max(int(w * scale), 1), max(int(h * scale), 1)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise ValueError(tr("截图编码失败", "Could not encode the screenshot"))
    return buf.tobytes()


class Model:
    """一个可调用的模型：提供方 + 它的预算 + 花费记录。builtin:model 和 builtin:scene 都用它。

    call() 可以从多个线程调用（比如局面循环和 glance ask），一次只进行一个调用。
    """

    def __init__(self, options: dict, default_tier: str, post=None, usage_path: Path | None = None):
        opts = dict(options)
        opts.setdefault("provider", "ollama")
        if not opts.get("model") and opts["provider"] in DEFAULT_MODEL:
            opts["model"] = DEFAULT_MODEL[opts["provider"]]
        self.provider = providers.make(opts, post)
        self.budget = make_budget(opts, default_tier)
        if self.budget.tier == "local" and not self.provider.local:
            raise ValueError(tr("{u} 不在本机，tier 要写 free 或 paid（防止账单失控）",
                                "{u} is not on this PC; set tier to free or paid (so the bill can't run away)", u=self.provider.base_url))
        if self.budget.tier == "paid" and not (self.budget.price_in or self.budget.price_out):
            raise ValueError(tr("tier 是 paid 时必须写 price_input_per_mtok 和 price_output_per_mtok（每百万 token 多少美元，看服务商的价格页）",
                                "tier paid needs price_input_per_mtok and price_output_per_mtok (US$ per million tokens, from the provider's price page)"))
        self.key = f"{self.provider.name}:{self.provider.model}"
        self.notified_day = ""  # 哪一天已经发过「预算用完」
        self.usage_path = usage_path
        self.timeout = float(options["timeout_s"]) if "timeout_s" in options else None
        self.pause_until = 0.0  # 调用失败后暂停到这个时间
        self.last_tokens = (0, 0)  # 上一次成功调用的 (输入, 输出) token 数
        self._lock = threading.Lock()

    def privacy_note(self, images: bool, who: str | None = None) -> str:
        who = who or tr("模型插件", "Model plugin")
        what = tr("屏幕文字和截图", "screen text and screenshots") if images else tr("屏幕文字", "screen text")
        if self.provider.local:
            return tr("{who}已开启：{key}，只在本机处理", "{who} on: {key}, processed on this PC only", who=who, key=self.key)
        return tr("{who}已开启：{key}，会把{what}发送到 {host}", "{who} on: {key}, will send {what} to {host}",
                  who=who, key=self.key, what=what, host=providers.host_of(self.provider.base_url))

    def load_usage(self, ctx) -> None:
        """启动时读回今天的花费记录。"""
        self.budget.load([r for r in read_usage(self.usage_path) if r.get("model") == self.key], ctx.now())
        if self.budget.calls:
            ctx.log.info(tr("%s 今天已经调用 %d 次，花费 $%.4f", "%s already called %d times today, spent $%.4f"), self.key, self.budget.calls, self.budget.spent)

    def usable(self, ctx, now: float) -> bool:
        """现在能不能调用。今天的额度用完时，发一次 lifecycle model_budget_reached。"""
        if now < self.pause_until:
            return False
        b = self.budget
        if b.exhausted(now):
            if self.notified_day != b.day:
                self.notified_day = b.day
                limit = ""
                if b.max_cost is not None:
                    limit = tr("花费 ${s:.4f} / 上限 ${m:g}", "spent ${s:.4f} / limit ${m:g}", s=b.spent, m=b.max_cost)
                if b.max_calls is not None and b.calls >= b.max_calls:
                    limit = tr("调用 {c} 次 / 上限 {m} 次", "{c} calls / limit {m}", c=b.calls, m=b.max_calls)
                ctx.emit("lifecycle", state="model_budget_reached",
                         detail=tr("{key} 今天的额度用完了（{limit}），明天 0 点后恢复",
                                   "{key} reached today's limit ({limit}); resumes after midnight", key=self.key, limit=limit))
            return False
        return b.ready(now)

    def call(self, ctx, prompt: str, images=None, timeout: float | None = None, system: str | None = None):
        """调用一次。成功返回 (回答, 毫秒, 美元)，失败返回 None。每次调用都记账。system：每次都一样的说明。"""
        with self._lock:
            t0 = time.monotonic()
            try:
                kwargs = {"system": system} if system else {}
                reply = self.provider.chat(prompt, images, timeout or self.timeout or self.provider.default_timeout, **kwargs)
                ok, err = True, ""
            except providers.ProviderError as e:
                reply, ok, err = None, False, str(e)
            latency = int((time.monotonic() - t0) * 1000)
            cost = self.budget.cost(reply.input_tokens, reply.output_tokens) if reply else 0.0
            end = ctx.now()
            self.budget.record(end, cost)
        write_usage(ctx, self.usage_path, {
            "ts": round(end, 3), "model": self.key, "tier": self.budget.tier, "ok": ok,
            "input_tokens": reply.input_tokens if reply else 0, "output_tokens": reply.output_tokens if reply else 0,
            "cost_usd": round(cost, 6), "latency_ms": latency,
        })
        if not ok:
            self.pause_until = end + FAIL_PAUSE
            ctx.log.warning(tr("调用 %s 失败：%s（%g 秒后再试）", "Calling %s failed: %s (retrying in %g s)"), self.key, err, FAIL_PAUSE)
            return None
        self.last_tokens = (reply.input_tokens, reply.output_tokens)
        return reply.text, latency, cost

    def warm_up_in_background(self, ctx) -> None:
        """本机模型：在后台先读进显存，第一次调用就不用等加载（setup 不能等它）。"""
        if not self.provider.local:
            return

        def run():
            t0 = time.monotonic()
            try:
                self.provider.warm_up()
            except providers.ProviderError as e:
                ctx.log.warning(tr("预先加载 %s 失败：%s", "Preloading %s failed: %s"), self.key, e)
                return
            ctx.log.info(tr("%s 已加载（%.0f 秒）", "%s loaded (%.0f s)"), self.key, time.monotonic() - t0)

        threading.Thread(target=run, name="model-warm-up", daemon=True).start()


def read_usage(path: Path | None) -> list[dict]:
    if path is None or not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(item, dict):
                out.append(item)
    return out


_usage_lock = threading.Lock()


def write_usage(ctx, path: Path | None, record: dict) -> None:
    if path is None:
        return
    try:
        with _usage_lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as e:
        ctx.log.warning(tr("写不进花费记录 %s：%s", "Can't write the usage log %s: %s"), path, e)


class ModelPlugin:
    """builtin:model。options 见模块说明和 README。"""

    def __init__(self, options: dict, log_dir: Path, post=None):
        self.triggers = parse_triggers(options.get("triggers"))
        self.usage_path = log_dir / USAGE_FILE
        self.main = Model(options, "local", post, self.usage_path)
        cascade = options.get("cascade")
        self.cascade = Model(cascade, "paid", post, self.usage_path) if cascade else None
        self.reuse_s = float(options.get("reuse_s", REUSE))
        self.min_change = float(options.get("min_change", MIN_CHANGE))
        self.PLUGIN = {"name": "builtin:model", "events": sorted(set().union(*(t.on for t in self.triggers)))}
        self.ctx = None
        self._answers: dict[str, tuple[float, str, str]] = {}  # 复用钥匙 -> (时间, 回答, 模型)
        self.skipped_stale = 0

    # ---- 插件接口 ----

    def setup(self, ctx) -> None:
        self.ctx = ctx
        images = any(t.image != "none" for t in self.triggers)
        for m in self._models():
            ctx.log.info(m.privacy_note(images))
            m.load_usage(ctx)
        self.main.warm_up_in_background(ctx)

    def on_event(self, event: dict) -> None:
        ctx = self.ctx
        now = ctx.now()
        for trigger in self.triggers:
            if not trigger.matches(event) or now - trigger.last_fired < trigger.cooldown_s:
                continue
            ts = event.get("ts", now)
            if now - ts > STALE:  # 积压太久的旧事件：现在再问已经没意义了
                self.skipped_stale += 1
                continue
            self._handle(trigger, event, now)

    def shutdown(self) -> None:
        if self.skipped_stale and self.ctx is not None:
            self.ctx.log.info(tr("模型插件因为事件积压超过 %g 秒，跳过了 %d 次触发", "Model plugin skipped triggers more than %g s behind: %d"), STALE, self.skipped_stale)

    # ---- 内部 ----

    def _models(self):
        return [self.main] + ([self.cascade] if self.cascade else [])

    def _handle(self, trigger: Trigger, event: dict, now: float) -> None:
        key = reuse_key(trigger, event)
        if key and key in self._answers:
            at, text, model_key = self._answers[key]
            if now - at < self.reuse_s:
                trigger.last_fired = now
                self._emit(event, trigger, self.main if model_key == self.main.key else self.cascade,
                           text, 0, 0.0, cached=True, escalated=model_key != self.main.key or None)
                return
        if not self.main.usable(self.ctx, now):
            return

        image = self._image(trigger, event)
        if image is not None and self.min_change > 0:
            small = thumb(image)
            old = trigger.last_thumb
            if old is not None and changed_fraction(small, old) < self.min_change:
                return  # 画面和上次问的时候几乎一样
            trigger.last_thumb = small
        jpeg = encode_jpeg(image) if image is not None else None
        prompt = self._prompt(trigger, event)
        trigger.last_fired = now

        reply = self.main.call(self.ctx, prompt + (escalate_hint() if self.cascade else ""), jpeg)
        if reply is None:
            return
        model, (text, latency, cost) = self.main, reply
        escalated = None
        if self.cascade and ESCALATE in text.upper():
            if not self.cascade.usable(self.ctx, self.ctx.now()):
                return
            reply = self.cascade.call(self.ctx, prompt, jpeg)
            if reply is None:
                return
            model, escalated = self.cascade, True
            text, latency2, cost2 = reply
            latency, cost = latency + latency2, cost + cost2
        if key:
            self._answers[key] = (now, text, model.key)
            if len(self._answers) > 500:
                self._answers = {k: v for k, v in self._answers.items() if now - v[0] < self.reuse_s}
        self._emit(event, trigger, model, text, latency, cost, escalated=escalated)

    def _emit(self, event, trigger, model, text, latency, cost, cached=None, escalated=None) -> None:
        fields = {"frame": event.get("frame", 0), "text": text, "trigger": trigger.label,
                  "provider": model.provider.name, "model": model.provider.model,
                  "latency_ms": latency, "cost_usd": round(cost, 6)}
        if cached:
            fields["cached"] = True
        if escalated:
            fields["escalated"] = True
        self.ctx.emit("model", **fields)

    def _image(self, trigger: Trigger, event: dict):
        if trigger.image == "none":
            return None
        bbox = event.get("bbox")
        if trigger.image == "region" and bbox:
            pad = 64  # 文字/图标周围多带一点，让模型看得懂上下文
            x, y, w, h = bbox
            return self.ctx.grab(bbox=[x - pad, y - pad, w + 2 * pad, h + 2 * pad])
        if trigger.image == "window" and bbox:
            x, y, w, h = bbox
            return self.ctx.grab(window_at=(x + w // 2, y + h // 2))
        if event.get("screen"):
            return self.ctx.grab(screen=event["screen"])
        return self.ctx.grab()

    def _prompt(self, trigger: Trigger, event: dict) -> str:
        parts = [trigger.prompt, "", describe_event(event)]
        if trigger.context_seconds > 0:
            lines, seen = [], set()
            for e in self.ctx.recent("text", trigger.context_seconds):
                line = f"{e.get('app') or '?'}：{e.get('text', '')}"
                if line not in seen:
                    seen.add(line)
                    lines.append(line)
            if lines:
                parts += ["", tr("最近 {n:g} 秒屏幕上出现过的文字：", "Text seen on screen in the last {n:g} seconds:", n=trigger.context_seconds)]
                parts += lines[-CONTEXT_LINES:]
        return "\n".join(parts)
