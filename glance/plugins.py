"""插件：读配置、加载插件文件、把事件分发给插件。

一个插件就是插件目录里的一个 .py 文件（内置插件 builtin:console、builtin:logfile 见 builtin_plugins.py）：
- 必须有 on_event(event)：event 是 dict，格式见 docs/events.md
- 可选 setup(ctx)：ctx.options 是配置里的参数，ctx.log 用来写日志；
  ctx.emit / ctx.recent / ctx.now / ctx.grab / ctx.scene 见 PluginContext
- 可选 shutdown()：退出前调用
- 可选 PLUGIN = {"name": ..., "events": ["text", ...]}：只接收列出的事件类型，不写就全收
- 可选 PLUGIN["min_priority"] = "high" / "normal"：只接收这个级别及以上的事件，外加 digest（v0.4）

每个插件有自己的线程和一个有上限的队列。主循环只往队列里放事件，从不等插件，
所以插件再慢、再出错，也不会拖慢截屏和 OCR。
"""

import collections
import copy
import importlib.util
import logging
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

from .eventlayer import at_least
from .events import PRIORITIES, SCHEMA, LifecycleEvent
from .i18n import tr

log = logging.getLogger("glance.plugins")

BUILTIN_PREFIX = "builtin:"
# 老配置里没有 plugins 时用这个，和 v0.1 的行为一致（控制台 + 日志文件）
DEFAULT_PLUGINS = [
    {"name": "builtin:console", "enabled": True},
    {"name": "builtin:logfile", "enabled": True},
]
DEFAULT_DIRS = ["./plugins"]
QUEUE_SIZE = 1000  # 每个插件的队列最多放这么多事件，满了丢最旧的
MAX_ERRORS = 10  # on_event 连续出错这么多次就禁用插件
BUILTIN_REST = 60.0  # 内置插件不永远禁用，歇这么多秒再试：多半是硬盘满了、文件被占着，过一会儿就好
SETUP_TIMEOUT = 5.0  # setup 超过这么多秒就跳过这个插件
SHUTDOWN_TIMEOUT = 5.0  # 退出时最多等每个插件这么多秒
HISTORY_SECONDS = 300.0  # 总线保留最近 5 分钟的事件，给 ctx.recent 用
HISTORY_MAX = 20000  # 最多保留这么多个（防止事件特别多时占太多内存）
# 高频事件：只发给在 PLUGIN["events"] 里明确写了它的插件（不写 events 的插件收不到），
# 而且没人订阅时主程序根本不生成
ON_DEMAND = {"frame_change"}


@dataclass
class PluginEntry:
    """配置里的一项。"""

    name: str
    enabled: bool = True
    options: dict = field(default_factory=dict)
    max_errors: int = MAX_ERRORS
    queue_size: int = QUEUE_SIZE


@dataclass
class PluginContext:
    """交给插件 setup(ctx) 的东西。ctx 可以存起来，在 on_event 里继续用。"""

    name: str
    options: dict
    log: logging.Logger
    bus: "Dispatcher | None" = None

    def emit(self, type: str, **fields) -> None:
        """往总线上发一个事件。事件带 source = 插件名，不会再发回给自己。"""
        if self.bus is not None:
            self.bus.emit_from(self.name, type, fields)

    def recent(self, type: str, seconds: float) -> list[dict]:
        """最近 seconds 秒内的某类事件（拷贝，旧的在前）。总线只保留最近 5 分钟。"""
        return self.bus.recent(type, seconds) if self.bus is not None else []

    def now(self) -> float:
        """现在的时间（Unix 秒）。回放时是正在回放的事件的时间，不是真实时间。"""
        return self.bus.now() if self.bus is not None else time.time()

    def grab(self, bbox=None, screen: int | None = None, window_at=None):
        """最新一帧画面的一块（numpy 数组拷贝，BGR）。屏蔽的窗口已经涂黑。

        bbox=[x, y, w, h]（虚拟桌面坐标）：取这一块；screen=N：取第 N 块屏幕；
        window_at=(x, y)：取这个点所在的窗口；都不写：整个画面。回放时返回 None。
        """
        grabber = self.bus.grabber if self.bus is not None else None
        return grabber(bbox=bbox, screen=screen, window_at=window_at) if grabber else None

    def windows(self) -> list[dict]:
        """最新一帧里的窗口，从最上层到最下层（见 Pipeline.windows）。回放时是空的。"""
        lister = self.bus.window_lister if self.bus is not None else None
        return lister() if lister else []

    def slower(self) -> int:
        """电脑忙，现在该慢几倍（1 = 不用放慢，见 pace.py）。定时看画面的插件把间隔乘上它。"""
        return self.bus.slower() if self.bus is not None else 1

    def scene(self) -> dict | None:
        """最新的「当前局面」（最近一个 scene 事件的拷贝，见 builtin:scene）。没有时返回 None。"""
        return self.bus.scene() if self.bus is not None else None


def setup_logging() -> None:
    """插件和 Glance 自己的提示（加载了哪个插件、插件出错等）打印到控制台。"""
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter(tr("[插件] ", "[plugin] ") + "%(message)s"))
    logging.getLogger("glance").addHandler(handler)
    logging.getLogger("glance").setLevel(logging.INFO)


def parse_config(config: dict, config_dir: Path) -> tuple[list[Path], list[PluginEntry]]:
    """从配置（glance-config.json 的内容）读出插件目录和插件列表。

    plugin_dirs 按配置文件所在的文件夹解析。没写 plugins 时用 DEFAULT_PLUGINS。
    """
    dirs = [(config_dir / d).resolve() for d in config.get("plugin_dirs", DEFAULT_DIRS)]
    entries = []
    for item in config.get("plugins", DEFAULT_PLUGINS):
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            log.warning(tr("配置里的插件项格式不对，已跳过：%r", "A plugin entry in the config is malformed, skipped: %r"), item)
            continue
        entries.append(PluginEntry(
            name=item["name"],
            enabled=bool(item.get("enabled", True)),
            options=dict(item.get("options") or {}),
            max_errors=int(item.get("max_errors", MAX_ERRORS)),
            queue_size=int(item.get("queue_size", QUEUE_SIZE)),
        ))
    return dirs, entries


def load_module(name: str, dirs: list[Path]):
    """在插件目录里找 name.py 并加载，返回模块；找不到或出错返回 None。"""
    for d in dirs:
        path = d / f"{name}.py"
        if path.is_file():
            break
    else:
        log.warning(tr("找不到插件 %s（在 %s 里找 %s.py）", "Plugin %s not found (looked in %s for %s.py)"),
                    name, tr("、", ", ").join(map(str, dirs)), name)
        return None
    try:
        spec = importlib.util.spec_from_file_location(f"glance_plugin_{name}", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    except Exception:
        log.exception(tr("加载 %s 出错，已跳过", "Loading %s failed, skipped"), name)
        return None
    if not callable(getattr(module, "on_event", None)):
        log.warning(tr("%s 没有 on_event(event) 函数，已跳过", "%s has no on_event(event) function, skipped"), name)
        return None
    return module


class PluginRunner:
    """一个插件：自己的线程 + 有上限的队列。"""

    def __init__(self, name: str, module, entry: PluginEntry, on_disabled: Callable[[str, str], None],
                 bus: "Dispatcher | None" = None):
        self.name = name
        self.bus = bus
        self.module = module
        self.entry = entry
        meta = getattr(module, "PLUGIN", None) or {}
        events = meta.get("events")
        self.events = set(events) if events else None  # None = 全部接收（ON_DEMAND 里的除外）
        minimum = meta.get("min_priority")
        self.min_priority = minimum if minimum in PRIORITIES else None  # None = 不挑优先级
        self.log = logging.getLogger(f"glance.plugin.{name}")
        self.dropped = 0  # 因为队列满被丢掉的事件数
        self.disabled = False
        self.builtin = False  # 内置插件（控制台、日志文件）
        self._back_at = 0.0  # 禁用了的内置插件，到这个时刻再试
        self._on_disabled = on_disabled
        self._queue: collections.deque = collections.deque()
        self._cond = threading.Condition()
        self._stopping = False
        self._setup_done = threading.Event()
        self._setup_ok = False
        self._abandoned = False  # setup 超时：线程以后醒了也直接退出
        self._thread = threading.Thread(target=self._run, name=f"plugin-{name}", daemon=True)

    def start(self, timeout: float = SETUP_TIMEOUT) -> bool:
        """启动线程并在线程里调用 setup。成功返回 True；失败或超时返回 False。"""
        self._thread.start()
        if not self._setup_done.wait(timeout):
            self._abandoned = True
            self.log.warning(tr("%s 的 setup 超过 %s 秒没完成，已跳过", "setup of %s took more than %s seconds, skipped"), self.name, timeout)
            return False
        return self._setup_ok

    def wants(self, event: dict) -> bool:
        if self.disabled and self.builtin and time.monotonic() >= self._back_at:
            self.disabled = False
        if self.disabled or event.get("source") == self.name:  # 自己发的事件不发回给自己
            return False
        kind = event.get("type")
        if self.min_priority is not None and kind != "digest" and not at_least(event, self.min_priority):
            return False
        if self.events is None:
            return kind not in ON_DEMAND
        return kind in self.events

    def put(self, event: dict) -> None:
        """放进队列（每个插件一份拷贝）。队列满了丢最旧的。从不阻塞。"""
        item = copy.deepcopy(event)
        with self._cond:
            if len(self._queue) >= self.entry.queue_size:
                self._queue.popleft()
                self.dropped += 1
            self._queue.append(item)
            self._cond.notify()

    def stop(self, timeout: float = SHUTDOWN_TIMEOUT) -> None:
        """处理完队列里剩下的事件，调用 shutdown()，最多等 timeout 秒。"""
        with self._cond:
            self._stopping = True
            self._cond.notify()
        if self._thread.is_alive():
            self._thread.join(timeout)
            if self._thread.is_alive():
                self.log.warning(tr("%s 退出超时", "%s took too long to stop"), self.name)

    def _run(self) -> None:
        setup = getattr(self.module, "setup", None)
        try:
            if setup is not None:
                setup(PluginContext(self.name, self.entry.options, self.log, self.bus))
            self._setup_ok = True
        except Exception:
            self.log.exception(tr("%s 的 setup 出错，已跳过", "setup of %s failed, skipped"), self.name)
        self._setup_done.set()
        if not self._setup_ok or self._abandoned:
            return

        errors = 0
        while True:
            with self._cond:
                while not self._queue and not self._stopping:
                    self._cond.wait()
                if not self._queue:  # 要退出了，而且队列已经空了
                    break
                event = self._queue.popleft()
            if self.disabled:
                continue
            try:
                self.module.on_event(event)
                errors = 0
            except Exception:
                errors += 1
                self.log.exception(tr("%s 处理事件出错（连续第 %d 次）", "%s failed to handle an event (%d in a row)"), self.name, errors)
                if errors >= self.entry.max_errors:
                    errors, self._back_at, self.disabled = 0, time.monotonic() + BUILTIN_REST, True
                    with self._cond:
                        self._queue.clear()
                    said = {"name": self.name, "n": self.entry.max_errors}
                    self._on_disabled(self.name, tr("{name}: 连续出错 {n} 次，{s:.0f} 秒后再试", "{name}: {n} errors in a row, trying again in {s:.0f} s", s=BUILTIN_REST, **said)
                                      if self.builtin else tr("{name}: 连续出错 {n} 次，已禁用", "{name}: {n} errors in a row, disabled", **said))
        self._shutdown()

    def _shutdown(self) -> None:
        fn = getattr(self.module, "shutdown", None)
        if fn is None:
            return
        try:
            fn()
        except Exception:
            self.log.exception(tr("%s 的 shutdown 出错", "shutdown of %s failed"), self.name)


class Dispatcher:
    """把事件发给所有插件。publish() 只放队列，不等插件。"""

    def __init__(self):
        self.runners: list[PluginRunner] = []
        # 插件线程里发现要禁用的插件，等主线程下一次 publish 时再发 lifecycle 事件
        self._disabled: list[str] = []
        self._lock = threading.Lock()
        self.emit: Callable[[Any], None] | None = None  # 用来发事件、编 seq（通常是 Emitter）
        # 取最新一帧的一块（Pipeline.grab）。回放时为 None，ctx.grab 返回 None
        self.grabber: Callable[..., Any] | None = None
        self.window_lister: Callable[[], list[dict]] | None = None  # Pipeline.windows；回放时为 None
        self.slower: Callable[[], int] = lambda: 1  # 电脑忙时该慢几倍（Pace.slower）
        # True = 正在实时观察屏幕，ctx.now() 用真实时间；回放时用最新事件的时间
        self.live = False
        self._history: collections.deque = collections.deque(maxlen=HISTORY_MAX)
        self._latest_ts: float | None = None
        self._scene: dict | None = None  # 最近一个 scene 事件
        self._current: dict[str, dict] = {}  # 最近的 lifecycle start 和 focus：运行中途才打开的插件要先知道这两样
        self._history_lock = threading.Lock()

    def load(self, dirs: list[Path], entries: list[PluginEntry], builtins: dict | None = None,
             timeout: float = SETUP_TIMEOUT) -> None:
        """加载并启动配置里启用的插件。出问题的插件跳过，不影响其他插件和启动。

        builtins：内置插件名 -> 用 options 创建插件对象的函数（见 builtin_plugins.py）。
        """
        builtins = builtins or {}
        for entry in entries:
            if not entry.enabled:
                continue
            builtin = entry.name.startswith(BUILTIN_PREFIX)
            if builtin:
                if entry.name not in builtins:
                    log.warning(tr("没有叫 %s 的内置插件，已跳过", "There is no built-in plugin called %s, skipped"), entry.name)
                    continue
                try:
                    module = builtins[entry.name](entry.options)
                except Exception as e:
                    log.warning(tr("%s 的配置有问题，已跳过：%s", "Config of %s has a problem, skipped: %s"), entry.name, e)
                    continue
            else:
                module = load_module(entry.name, dirs)
                if module is None:
                    continue
            runner = PluginRunner(entry.name, module, entry, self._note_disabled, self)
            runner.builtin = builtin
            if runner.start(timeout):
                self.runners.append(runner)
                if not builtin:  # 内置插件不提示，保持和 v0.1 一样的输出
                    log.info(tr("已加载插件 %s", "Loaded plugin %s"), entry.name)

    def turn(self, name: str, on: bool, entries: list[PluginEntry], builtins: dict) -> bool:
        """运行中途打开或关掉一个内置插件，选项照配置里写的。返回成没成功。"""
        old = [r for r in self.runners if r.name == name]
        if not on:
            self.runners = [r for r in self.runners if r.name != name]  # 换一个新列表：别的线程可能正在用旧的发事件
            for r in old:
                r.stop()
            return True
        if old:
            return True
        mine = [e for e in entries if e.name == name] or [PluginEntry(name)]
        self.load([], [replace(e, enabled=True) for e in mine], builtins)
        new = [r for r in self.runners if r.name == name]
        with self._history_lock:  # 拿着锁：这时来的新事件会排在后面，不会被旧的盖掉
            for event in self._current.values():
                for r in new:
                    if r.wants(event):
                        r.put(event)
        return bool(new)

    def add(self, runner: PluginRunner, timeout: float = SETUP_TIMEOUT) -> bool:
        """直接加一个插件（测试用）。"""
        if runner.start(timeout):
            self.runners.append(runner)
            return True
        return False

    def wants_type(self, kind: str) -> bool:
        """有没有插件明确订阅了这类事件（主程序用它决定要不要生成 frame_change）。"""
        return any(r.events is not None and kind in r.events for r in self.runners)

    def emit_from(self, source: str, kind: str, fields: dict) -> None:
        """插件发事件：补上 schema、type、ts、source、modality、priority（和 location），交给 emit 编 seq 后发布。"""
        event = {"schema": SCHEMA, "type": kind, "ts": self.now(), "frame": 0, "modality": "screen"}
        event.update(fields)
        event.pop("seq", None)  # 序号统一由 emit 编
        event["type"], event["source"] = kind, source
        if event.get("priority") not in PRIORITIES:
            event["priority"] = "normal"
        if "location" not in event and isinstance(event.get("bbox"), list) and "screen" in event:
            event["location"] = {"space": "screen", "screen": event["screen"], "bbox": list(event["bbox"])}
        if self.emit is not None:
            self.emit(event)
        else:
            self.publish(event)

    def now(self) -> float:
        if self.live or self._latest_ts is None:
            return time.time()
        return self._latest_ts

    def recent(self, kind: str, seconds: float) -> list[dict]:
        with self._history_lock:
            if self._latest_ts is None:
                return []
            cutoff = self.now() - seconds
            return [copy.deepcopy(e) for e in self._history if e.get("type") == kind and e.get("ts", 0) >= cutoff]

    def scene(self) -> dict | None:
        with self._history_lock:
            return copy.deepcopy(self._scene)

    def _remember(self, event: dict) -> None:
        if event.get("type") == "scene":
            with self._history_lock:
                self._scene = event
        if event.get("type") == "focus" or event.get("type") == "lifecycle" and event.get("state") == "start":
            with self._history_lock:
                self._current[event["type"]] = event
        ts = event.get("ts")
        if not isinstance(ts, (int, float)):
            return
        with self._history_lock:
            if self._latest_ts is None or ts > self._latest_ts:
                self._latest_ts = ts
            self._history.append(event)
            cutoff = self._latest_ts - HISTORY_SECONDS
            while self._history and self._history[0].get("ts", 0) < cutoff:
                self._history.popleft()

    def publish(self, event: dict) -> None:
        self._remember(event)
        for runner in self.runners:
            if runner.wants(event):
                runner.put(event)
        self._flush_disabled()

    def shutdown(self) -> None:
        """停止所有插件，报告每个插件丢了多少事件。"""
        self._flush_disabled()
        # 倒着停：后加载的插件（比如 builtin:model）收尾时发的事件，前面的控制台、日志文件还能收到
        for runner in reversed(self.runners):
            runner.stop()
        for runner in self.runners:
            if not runner.builtin or runner.dropped:
                log.info(tr("%s 已停止，因队列满丢弃了 %d 个事件", "%s stopped, dropped %d events because its queue was full"),
                         runner.name, runner.dropped)

    def _note_disabled(self, name: str, detail: str) -> None:
        with self._lock:
            self._disabled.append(detail)

    def _flush_disabled(self) -> None:
        with self._lock:
            pending, self._disabled = self._disabled, []
        if self.emit is None:
            return
        for detail in pending:
            self.emit(LifecycleEvent(state="plugin_disabled", detail=detail))
