"""图形界面（v0.6）：python -m glance gui，或者双击 start.bat。

一个主窗口（首页、观察范围、高级设置……）加一个右下角的托盘图标。这里只管界面和设置，不看屏幕：
真正在看的是另一个 Glance 进程（python -m glance --gui-child），由 Engine 启动和停止。
- 暂停 = 停掉那个进程，所以暂停时什么都不看、不记；
- 改设置 = 写进 glance-config.json，再把那个进程重开一次；
- 它把事件一行一个 JSON 写到标准输出，首页的「占用」和「最近识别」就来自这里，只放在内存里；
- 界面关了或者崩了，它的标准输入会断开，它就自己停下，不会偷偷留在后台。

窗口用系统自带的 WebView2 显示 gui.html（pywebview 库），托盘用 pystray 库。
Glance 自己的窗口对那个进程是黑的（--hide-app），不然「最近识别」会被它再看一遍，没完没了。
"""

import collections
import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

from . import __version__, connect, features, i18n, logstore, mask, picker, second_look, selection, tags, update
from .i18n import tr
from .plugins import DEFAULT_PLUGINS
from .selection import ALLOW, DENY, Selection
from .state import SWITCH_ROLES
from .uia import STATE_ZH

MARK = "\x1e"  # 标准输出里，事件那一行以它开头；别的行是普通提示
OTHER = "other_apps"  # 配置里多记一份：现在没在用的那个模式选了哪些软件，换模式时不会丢
SETTLE_S = 1.2  # 改完设置等这么久没有再改，才重开
STOP_S = 15.0  # 停的时候最多等这么久，再不停就强行关掉
SILENT_S = 90.0  # 看屏幕的进程每 10 秒报一次占用，这么久没消息就是卡死了：关掉重开
RETRY_WAITS = (2.0, 10.0, 30.0, 60.0, 300.0)  # 意外停下后等多久再开：第 1 次、第 2 次……之后一直是最后这个
STEADY_S = 600.0  # 好好跑了这么久才又停下，就从第 1 次重新算
RECENT = 5  # 首页显示几条「最近识别」
UPDATE_EVERY = 24 * 3600.0  # 自动检查更新的间隔（秒）
OWN = picker.OWN  # 界面自己的程序名（start.bat 用 pythonw.exe 打开它）
FORWARD = {"lifecycle", "stats", "text", "uia", "focus", "object", "motion", "trend", "label", "scene", "model", "rule", "icon", "features", "download"}

TRAY, QUIT = "tray", "quit"  # 点窗口的 × 时：收到托盘（默认）/ 完全退出。配置里写 "gui": {"on_close": "quit"}
OFF, STARTING, ON, STOPPING, ERROR = "off", "starting", "on", "stopping", "error"
FEATURES = {"uia": None, "objects": "builtin:objects", "motion": "builtin:motion", "mcp": "builtin:mcp",
            "memory": "builtin:memory", "log": "builtin:logfile"}
PUSH = "push"  # 「状态变化提醒」：builtin:mcp 的 push 选项，不是单独的插件
SECOND = "second_look"  # 「再看一眼」：builtin:objects 的 second_look 选项


# ---- 看屏幕的那个进程里用的（--gui-child） ----

def child_sink(publish, out=None):
    """包住分发器的 publish：事件照常发给插件，另外写一行给界面。"""
    out = out or sys.stdout

    def sink(event: dict) -> None:
        publish(event)
        if event.get("type") in FORWARD:
            out.write(MARK + json.dumps(event, ensure_ascii=False) + "\n")
            out.flush()

    return sink


def stop_when_closed(fd: int = 0) -> threading.Event:
    """标准输入断开（界面要它停，或者界面没了）时，返回的 Event 会被设上。"""
    closed = threading.Event()

    def wait():
        try:
            while os.read(fd, 1024):  # 不用 sys.stdin.read()：它占着锁，这边出错退出时 Python 会再报一个错
                pass
        except OSError:
            pass
        closed.set()

    threading.Thread(target=wait, name="gui-stdin", daemon=True).start()
    return closed


# ---- 设置（glance-config.json） ----

def write_config(data: dict, path: Path) -> None:
    """先写到旁边的临时文件再换过去，写到一半断电也不会弄坏原来的。"""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    selection.file_retry(lambda: os.replace(tmp, path))


def feature_on(config: dict, name: str) -> bool:
    if name == PUSH:
        push = _mcp_options(config).get("push")
        return push.get("enabled", True) is not False if isinstance(push, dict) else bool(push)
    if name == SECOND:
        return any(second_look.wanted(p.get("options") or {}) for p in config.get("plugins", []) if isinstance(p, dict) and p.get("name") == FEATURES["objects"])
    if name == "uia":
        return bool((config.get("uia") or {}).get("enabled", False))
    return any(p.get("name") == FEATURES[name] and p.get("enabled", True)
               for p in config.get("plugins", DEFAULT_PLUGINS) if isinstance(p, dict))


def set_feature(config: dict, name: str, on: bool) -> None:
    """开关一个功能。只动 enabled，别的选项原样保留；配置里还没有这一项就加上。"""
    if name == PUSH:
        push = _mcp_options(config).get("push")
        if on != feature_on(config, PUSH):
            _set_mcp_option(config, "push", {**push, "enabled": on} if isinstance(push, dict) else on or None)
        return
    if name == SECOND:
        if on != feature_on(config, SECOND):
            _set_second_look(config, on)
        return
    if name == "uia":
        config["uia"] = {**(config.get("uia") or {}), "enabled": on}
        return
    plugins = config.setdefault("plugins", [dict(p) for p in DEFAULT_PLUGINS])
    mine = [p for p in plugins if isinstance(p, dict) and p.get("name") == FEATURES[name]]
    for p in mine:
        p["enabled"] = on
    if on and not mine:
        plugins.append({"name": FEATURES[name], "enabled": True})


def _set_second_look(config: dict, on: bool) -> None:
    if not any(isinstance(p, dict) and p.get("name") == FEATURES["objects"] for p in config.get("plugins", [])):
        set_feature(config, "objects", True)
        set_feature(config, "objects", False)  # 只记下选项，不顺手打开物体识别
    for p in config["plugins"]:
        if isinstance(p, dict) and p.get("name") == FEATURES["objects"]:
            options = p.get("options") or {}
            old = options.get(SECOND)
            p["options"] = {**options, SECOND: {**old, "enabled": on} if isinstance(old, dict) else on}


# 「设置」页里存在配置 "gui" 下面的几项：可以选什么，第一个是默认
GUI_CHOICES = {"on_close": (TRAY, QUIT), "theme": ("system", "light", "dark"), "check_updates": (True, False)}
FPS_CHOICES = (60, 30, 15)
BACK_CHOICES = (30, 10, 0)
LOG_DAYS = (0, 7, 30, 90)  # 日志保留几天，0 = 一直保留
LOG_DIR = Path("logs")
TEXT_MODES = (mask.FULL, mask.PRIVACY)  # 没选过时界面先问一次，选好之前照隐私模式运行


def gui_option(config: dict, name: str):
    """配置里没写、或者写错了，用默认。"""
    gui = config.get("gui")
    value = gui.get(name) if isinstance(gui, dict) else None
    return value if value in GUI_CHOICES[name] else GUI_CHOICES[name][0]


def look_back(config: dict) -> float:
    """AI 最多能回看几秒。"""
    return _mcp_options(config).get("look_back_s", BACK_CHOICES[0])


def set_look_back(config: dict, seconds: float) -> None:
    _set_mcp_option(config, "look_back_s", seconds)


def _mcp_options(config: dict) -> dict:
    return next((p.get("options") or {} for p in config.get("plugins", []) if isinstance(p, dict) and p.get("name") == FEATURES["mcp"]), {})


def _set_mcp_option(config: dict, name: str, value) -> None:
    if not any(isinstance(p, dict) and p.get("name") == FEATURES["mcp"] for p in config.get("plugins", [])):
        set_feature(config, "mcp", True)
        set_feature(config, "mcp", False)  # 只记下选项，不顺手打开 AI 访问
    for p in config["plugins"]:
        if isinstance(p, dict) and p.get("name") == FEATURES["mcp"]:
            p["options"] = {**(p.get("options") or {}), name: value}


def app_lists(config: dict) -> dict[str, list[str]]:
    """两个模式各自选了哪些软件。"""
    mode = config.get("mode", DENY)
    lists = {mode: config.get("apps", []), (DENY if mode == ALLOW else ALLOW): config.get(OTHER, [])}
    return {m: sorted({a.lower() for a in apps}) for m, apps in lists.items()}


def set_watch(config: dict, mode: str, lists: dict[str, list[str]]) -> None:
    config["mode"] = mode
    config["apps"] = sorted(lists[mode])
    config[OTHER] = sorted(lists[DENY if mode == ALLOW else ALLOW])


# ---- 首页上的字 ----

class Recent:
    """把事件变成首页「最近识别」里的一句话。只在内存里。"""

    def __init__(self):
        self.lines: collections.deque = collections.deque(maxlen=RECENT)  # 新的在前
        self._switches: dict[tuple, str] = {}  # (程序, 名字) -> 上次的状态

    def feed(self, event: dict) -> None:
        text = " ".join(self._say(event).split())
        if text and not any(line["text"] == text for line in self.lines):
            self.lines.appendleft({"at": f"{datetime.fromtimestamp(event.get('ts') or time.time()):%H:%M:%S}", "text": text[:120]})

    def _say(self, e: dict) -> str:
        kind, app = e.get("type"), (e.get("app") or "").removesuffix(".exe")
        if kind == "uia" and e.get("role") in SWITCH_ROLES:
            key, state = (app, e.get("name")), e.get("state")
            before = self._switches.get(key)
            if state:
                self._switches[key] = state
            if not state or before in (None, state):  # 切到一个窗口会一下读到几十个，只说变了的
                return ""
            return tr("{a}：{n} → {s}", "{a}: {n} → {s}", a=app, n=e.get("name") or "", s=tr(STATE_ZH.get(state, state), state))
        if kind == "uia" and e.get("role") not in ("text", "edit", "document"):
            return ""
        if kind in ("text", "uia"):
            text = e.get("text") if kind == "text" else e.get("value") or e.get("name")
            where = (app or tr("屏幕", "screen")) + (f" · {e['tag']}" if e.get("tag") else "")
            return tr("{a}：{t}", "{a}: {t}", a=where, t=text) if text else ""
        if kind == "object":
            return tr("{t}（推测）", "{t} (a guess)", t=e["text"]) if e.get("text") else ""
        if kind == "focus" and (e.get("closed") or "").startswith(OWN):  # 关掉的是界面自己，不用说
            return (e.get("text") or "").replace(tr("关掉了 {closed}；", "Closed {closed}. ", closed=e["closed"]), "") if e.get("app") != OWN else ""
        if kind == "focus" and e.get("app") == OWN:
            return ""
        if kind in ("focus", "motion", "trend", "label", "rule", "icon", "model"):
            return e.get("text") or ""
        return (e.get("summary") or "") if kind == "scene" else ""


def load_word(stats: dict) -> str:
    """占用用一个词说。按处理器和显卡里更忙的那个算。"""
    if stats.get("slower"):
        return tr("电脑正忙，Glance 已自动放慢", "the PC is busy, Glance slowed itself down")
    most = max(stats.get("cpu") or 0, stats.get("gpu") or 0)
    if most < 10:
        return tr("较低", "low")
    return tr("中等", "medium") if most < 25 else tr("较高", "high")


# ---- 启动、停止看屏幕的进程 ----

def crash_note(lines: list[str]) -> None:
    """记下看屏幕的进程意外停下的时间和它最后的几行提示，好知道跑几天的过程里出过什么事。"""
    path = LOG_DIR / logstore.CRASHES
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        full = path.exists() and path.stat().st_size > 1 << 20
        with open(path, "w" if full else "a", encoding="utf-8") as f:
            f.write("\n".join([f"[{datetime.now():%Y-%m-%d %H:%M:%S}]", *lines, "", ""]))
    except OSError:
        pass


def download_size(names: list[str]) -> dict:
    """开这几个功能要先下载多少（见 objects.download_size）。在另一个进程里算：要试显卡，试过的显存在这个进程里就不还了。算不出来时 mb 是 None。"""
    try:
        done = subprocess.run([*child_command()[:3], "download-size", *names], capture_output=True, encoding="utf-8", errors="replace", timeout=60,
                              env={**os.environ, "PYTHONIOENCODING": "utf-8"}, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return json.loads(done.stdout.splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return {"mb": None, "small": False, "free_mb": None}


def child_command() -> list[str]:
    exe = Path(sys.executable)
    python = exe.with_name("python.exe") if exe.name.lower() == "pythonw.exe" else exe
    return [str(python), "-m", "glance", "--gui-child", "--hide-app", OWN]


class Engine:
    """看屏幕的进程。start / stop / restart 都马上返回，真正的活在自己的线程里一件一件做。"""

    def __init__(self, command: list[str], on_change=lambda: None, settle_s: float = SETTLE_S):
        self.command = command
        self.on_change = on_change
        self.settle_s = settle_s
        self.status = OFF
        self.waiting = ""  # 选好的显示器没接上，正在等它：给人看的一句话
        self.error = ""
        self.stats: dict = {}
        self.ai: dict | None = None  # 最近一个 features 事件：连着哪些 AI、开着哪些功能
        self.download: dict | None = None  # 最近一个 download 事件：物体识别的模型下载到哪了；下完就没有了
        self.recent = Recent()
        self._proc = None
        self._want = False
        self._again_at = None  # 到这个时间重开一次；None = 不用重开
        self._ran = False  # 按了开始以后，有没有真的看起来过：看起来过又停了，才自动重开；一开始就起不来的，报错让人看
        self._on_at = None  # 这一次从什么时候开始看的
        self._heard = 0.0  # 上一次收到它的消息
        self._fails = 0  # 连着意外停下几次
        self._retry_at = None  # 意外停下后，到这个时间再开
        self._closing = False
        self._jobs: collections.deque = collections.deque()  # 要在进程停着时做的事：(函数, 放结果的 dict, 做完的 Event)
        self._tail: collections.deque = collections.deque(maxlen=20)  # 普通提示的最后几行，出错时给人看
        self._cond = threading.Condition()
        self._thread = threading.Thread(target=self._loop, name="gui-engine", daemon=True)
        self._thread.start()

    def start(self) -> None:
        self._set(STARTING)
        with self._cond:
            self._want = True
            self._ran, self._fails, self._retry_at = False, 0, None
            self._cond.notify()

    def stop(self) -> None:
        self._set(STOPPING)
        with self._cond:
            self._want = False
            self._again_at = None
            self._cond.notify()

    def restart(self) -> None:
        """设置变了。没在看就什么都不做，下次开始时自然用新设置。"""
        with self._cond:
            if self._want:
                self._again_at = time.monotonic() + self.settle_s
                self._cond.notify()

    def while_stopped(self, job):
        """先停下看屏幕的进程，做完 job 再照旧开着。等到做完才返回 job 的结果。"""
        out, done = {}, threading.Event()
        with self._cond:
            self._jobs.append((job, out, done))
            self._cond.notify()
        while not done.wait(0.5):
            if not self._thread.is_alive():
                raise RuntimeError(tr("Glance 正在退出", "Glance is quitting"))
        if "error" in out:
            raise out["error"]
        return out["value"]

    def close(self) -> None:
        with self._cond:
            self._closing, self._want = True, False
            self._cond.notify()
        self._thread.join(STOP_S + 5)

    def _set(self, status: str, error: str = "") -> None:
        if (status, error) != (self.status, self.error):
            self.status, self.error = status, error
            self.on_change()

    def _died(self, error: str) -> None:
        """看屏幕的进程意外停下了：记一笔，过一会儿自动重开。越停越频繁就等得越久，但不放弃。"""
        lines = list(self._tail)
        crash_note(lines or [error])
        if not self._ran:  # 从来没成功过：多半是设置或安装有问题，重开也没用
            with self._cond:
                self._want = False
            self._set(ERROR, error)
            return
        if self._on_at is not None and time.monotonic() - self._on_at >= STEADY_S:
            self._fails = 0
        self._retry_at = time.monotonic() + RETRY_WAITS[min(self._fails, len(RETRY_WAITS) - 1)]
        self._fails += 1
        self.stats, self.ai = {}, None
        self._set(STARTING, error)

    def _loop(self) -> None:
        looked = time.monotonic()
        while True:
            with self._cond:
                self._cond.wait(0.2)
                now = time.monotonic()
                if now - looked > 5:  # 电脑刚睡醒，或者刚才在忙别的：重新开始等它的消息
                    self._heard = now
                looked = now
                want, closing = self._want, self._closing
                again = want and self._again_at is not None and time.monotonic() >= self._again_at
                if again:
                    self._again_at = self._retry_at = None
                job, out, done = self._jobs.popleft() if self._jobs else (None, None, None)
            if self._proc is not None and self.status == ON and now - self._heard > SILENT_S:  # 平时每 10 秒就有一条
                self._tail.append(tr("Glance 卡住了，没有反应", "Glance froze"))
                self._proc.kill()
                self._proc.wait()
            if self._proc is not None and self._proc.poll() is not None:  # 自己退出了
                self._reader.join(2)
                self._proc = None
                self.waiting = ""
                self._died("\n".join(list(self._tail)[-3:]) or tr("Glance 已意外停止", "Glance stopped by itself"))
                want = self._want
            if self._proc is not None and (again or job or not want):
                self._set(STARTING if want else STOPPING)
                self._halt()
            if job:
                try:
                    out["value"] = job()
                except Exception as e:  # 交给等着的那一边去报
                    out["error"] = e
                done.set()
            if self._proc is None and not want and self.status != ERROR:
                self._set(OFF)
            if self._proc is None and want and (self._retry_at is None or now >= self._retry_at):
                self._retry_at = None
                self._launch()
            if closing:
                return

    def _launch(self) -> None:
        self.stats, self.ai, self.download = {}, None, None
        self.waiting = ""
        self._tail.clear()
        self._on_at = None
        self._set(STARTING, self.error if self._fails else "")
        try:
            self._proc = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                encoding="utf-8", errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"},
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            with self._cond:
                self._want = False
            self._set(ERROR, str(e))
            return
        self._reader = threading.Thread(target=self._read, args=(self._proc,), name="gui-reader", daemon=True)
        self._reader.start()

    def _halt(self) -> None:
        proc, self._proc = self._proc, None
        try:
            proc.stdin.close()
        except OSError:  # 已经没了
            pass
        try:
            proc.wait(STOP_S)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        self.stats, self.ai, self.download = {}, None, None
        self.waiting = ""

    def _read(self, proc) -> None:
        for line in proc.stdout:
            head, mark, body = line.rstrip("\n").partition(MARK)
            if head.strip():
                self._tail.append(head.strip())
            if not mark:
                continue
            try:
                event = json.loads(body)
            except ValueError:
                continue
            if proc is not self._proc:  # 正在停，剩下的不要了
                continue
            self._heard = time.monotonic()
            if event.get("type") == "stats":
                self.stats = event
            elif event.get("type") == "features":
                self.ai = event
            elif event.get("type") == "download":
                self.download = event if event.get("state") != "done" else None
            elif event.get("type") == "lifecycle":
                if event.get("state") == "waiting":  # 状态还是「正在启动」：照样能暂停、能改选别的屏幕
                    self.waiting = event.get("detail", "")
                    self.on_change()
                elif event.get("state") == "start":
                    self.waiting = ""
                    self._ran, self._on_at = True, self._heard
                    self._set(ON)
            else:
                self.recent.feed(event)


# ---- 界面能调用的 ----

class Api:
    """gui.html 里的 pywebview.api。名字以 _ 开头的，网页碰不到。"""

    def __init__(self, engine: Engine, path: Path = selection.CONFIG_PATH):
        self._engine = engine
        self._path = path
        self._lock = threading.Lock()
        self._thumbs: dict[str, str] = {}
        self._names: dict[str, str] = {}  # 程序名 -> 给人看的名字
        self._changed = lambda: None  # 托盘用：满载档变了要更新菜单
        self._updater = update.Updater()
        self._relaunch = lambda: None  # 更新装好以后：退出，再打开新的

    def _edit(self, change, restart: bool = True) -> dict:
        with self._lock:
            config = selection.read_config(self._path)
            before = dict(config)
            change(config)
            logstore.first_setup(before, config, LOG_DIR)
            write_config(config, self._path)
        if restart:
            self._engine.restart()
        self._changed()
        return self.state()

    def _saved(self) -> bool:
        return "mode" in selection.read_config(self._path)

    def state(self) -> dict:
        """首页和高级设置页要的全部东西。配置文件写坏了时 status 是 error。"""
        engine = self._engine
        out = {"lang": i18n.lang, "status": engine.status, "error": engine.error, "waiting": engine.waiting, "recent": list(engine.recent.lines),
               "usage": None, "features": {}, "mode": DENY, "apps": [], "monitor": 0, "full": False, "first": False,
               "auto": True, "ai": (engine.ai or {}).get("ai") or [], "ai_on": (engine.ai or {}).get("on") or [], "version": __version__, "update": self._updater.state(), "settings": None, "download": engine.download}
        if engine.stats:
            s = engine.stats
            out["usage"] = {"word": load_word(s), "cpu": s.get("cpu"), "gpu": s.get("gpu"), "mem_mb": _tree_mb() or s.get("mem_mb"), "total_mb": _total_mb()}
        try:
            config = selection.read_config(self._path)
            sel = selection.load(self._path) or Selection()
            out.update(mode=sel.mode, apps=sel.apps, monitor=sel.monitor, full=config.get("power") == "full",
                       features={n: feature_on(config, n) for n in (*FEATURES, PUSH, SECOND)}, auto=features.allowed(config), first="mode" not in config,
                       settings={**{n: gui_option(config, n) for n in GUI_CHOICES}, "language": config.get("language", "auto"),
                                 "max_fps": config.get("max_fps", FPS_CHOICES[0]), "look_back": look_back(config), "text_mode": mask.text_mode(config),
                                 "log_days": logstore.settings(config).days, "autostart": autostart_on()})
        except (ValueError, OSError) as e:
            out.update(status=ERROR, error=tr("glance-config.json 读不了：{e}", "Can't read glance-config.json: {e}", e=e))
        return out

    def toggle(self) -> dict:
        if self._engine.status in (ON, STARTING):
            self._engine.stop()
        else:
            if not self._saved():  # 第一次：把「观察范围」页上现在的选择存下来，不然看屏幕的进程会弹出旧的选择窗口
                self._edit(lambda c: set_watch(c, c.get("mode", DENY), app_lists(c)))
            self._engine.start()
        return self.state()

    def set_full(self, full: bool) -> dict:
        return self._edit(lambda c: c.update(power="full" if full else "daily"))

    def set_feature(self, name: str, on: bool) -> dict:
        if name not in (*FEATURES, PUSH, SECOND):
            raise ValueError(name)
        return self._edit(lambda c: set_feature(c, name, bool(on)))

    def download_size(self, name: str) -> dict:
        """打开这个功能前问：要下载多少 MB。"""
        names = [name]
        if name == "objects" and feature_on(selection.read_config(self._path), SECOND):  # 「物体复核」早就开着，跟着物体识别一起开始用
            names.append(SECOND)
        return download_size(names)

    def retry_download(self) -> dict:
        self._engine.restart()
        return self.state()

    def set_auto(self, on: bool) -> dict:
        return self._edit(lambda c: c.update(ai_auto=bool(on)))

    def set_option(self, name: str, value) -> dict:
        """「设置」页。只有影响看屏幕的几项才重开那个进程。"""
        choices = {**GUI_CHOICES, "language": i18n.LANGUAGES, "max_fps": FPS_CHOICES, "look_back": BACK_CHOICES, "text_mode": TEXT_MODES, "log_days": LOG_DAYS,
                   "autostart": (True, False)}
        if value not in choices[name]:
            raise ValueError(f"{name}: {value!r}")
        if name == "autostart":
            set_autostart(value)
            return self.state()
        if name == "language":
            i18n.set_language(value)
        if name == "look_back":
            return self._edit(lambda c: set_look_back(c, value))
        if name == "log_days":  # 旧日志由看屏幕的进程删，它重开时就清
            return self._edit(lambda c: c.update(logs={**(c.get("logs") or {}), "days": value}))
        if name in GUI_CHOICES:
            return self._edit(lambda c: c.update(gui={**(c.get("gui") or {}), name: value}), restart=False)
        return self._edit(lambda c: c.update({name: value}))

    def check_update(self) -> dict:
        threading.Thread(target=self._updater.check, name="gui-update", daemon=True).start()
        return self.state()

    def install_update(self) -> dict:
        if self._updater.install():
            self._relaunch()
        return self.state()

    def open_logs(self) -> None:
        LOG_DIR.mkdir(exist_ok=True)
        os.startfile(LOG_DIR.resolve())

    def storage(self, days: float | None = None) -> dict:
        """硬盘上存了多少。days：改成保留这么多天的话，会删掉几个日志、多大。"""
        config = selection.read_config(self._path)
        out = logstore.survey(config, LOG_DIR)
        s = logstore.settings(config)
        out["max_mb"] = s.max_mb
        if days is not None:
            old = logstore.expired(LOG_DIR, logstore.Settings(days, s.max_mb), time.time())
            out.update(old=len(old), old_bytes=sum(p.stat().st_size for p in old))
        return out

    def clear_records(self) -> dict:
        """「清空记录」：删掉全部日志、长期记忆和 AI 交代盯着的事，不能恢复。确认在网页里做。AI 碰不到这里。"""
        def job():
            self._engine.recent = Recent()  # 首页上那几句也不留
            return logstore.clear(selection.read_config(self._path), LOG_DIR)

        return {"cleared": self._engine.while_stopped(job), **self.storage()}

    def open_config(self) -> None:
        subprocess.Popen(["notepad.exe", str(self._path.resolve())])

    def set_mode(self, mode: str) -> dict:
        if mode not in (ALLOW, DENY):
            raise ValueError(mode)
        return self._edit(lambda c: set_watch(c, mode, app_lists(c)))

    def set_monitor(self, monitor: int) -> dict:
        return self._edit(lambda c: c.update(monitor=int(monitor)))

    def flip_app(self, app: str) -> dict:
        def change(config):
            lists, mode = app_lists(config), config.get("mode", DENY)
            lists[mode] = sorted(set(lists[mode]) ^ {app.lower()})
            set_watch(config, mode, lists)

        return self._edit(change)

    def windows(self, refresh: bool = False) -> dict:
        """「观察范围」页的卡片。Glance 看不到的软件不截图，也不留它以前的缩略图。"""
        from .backends.mss_backend import monitors
        from .windows import app_title, grab_window, list_windows

        sel = selection.load(self._path) or Selection()
        apps = picker.open_apps(list_windows())
        if refresh:
            self._thumbs.clear()
        cards = []
        for app in sorted(set(apps) | set(sel.apps)):
            seen = sel.keeps(app)
            if app not in self._names and app in apps:
                self._names[app] = app_title(apps[app][0])
            if not seen:
                self._thumbs.pop(app, None)
            elif app not in self._thumbs:
                win = picker.main_window(apps.get(app, []))
                img = grab_window(win) if win is not None else None
                if img is not None and img.size:
                    self._thumbs[app] = picker.png_base64(picker.thumbnail(img))
            cards.append({"app": app, "name": self._names.get(app) or app, "seen": seen, "sub": picker.card_text(app, apps.get(app, []), False), "img": self._thumbs.get(app, "")})
        return {"cards": cards, "monitors": len(monitors(0)[1])}


    # ---- 「连接 AI」页 ----

    def connection(self) -> dict:
        """ChatGPT、Antigravity 连上没有，和给其他助手复制的内容。"""
        return connect.state(LOG_DIR)

    def connect_app(self, name: str, on: bool) -> dict:
        connect.set_app(name, bool(on), LOG_DIR)
        return self.connection()

    # ---- 「标签」页 ----

    def tags(self) -> dict:
        """哪些软件用哪一套标签，和每一套里有什么。"""
        from .windows import app_title, list_windows

        config = selection.read_config(self._path)
        rows = [{"app": r["app"], "title": r.get("title") or "", "set": r["set"]} for r in config.get("tag_apps") or []]
        own, builtin = config.get("tag_sets") or {}, tags.builtin_sets()
        sets = [{"key": k, "title": s.get("title") or k, "builtin": k in builtin, "changed": k in builtin and k in own,
                 "moving": bool(s.get("moving")), "labels": s.get("labels") or []} for k, s in tags.all_sets(config).items()]
        for app, wins in picker.open_apps(list_windows()).items():
            self._names.setdefault(app, app_title(wins[0]))
        names = {**{r["app"]: r["app"] for r in rows}, **self._names}
        return {"rows": rows, "sets": sets, "apps": sorted(({"app": a, "name": n} for a, n in names.items()), key=lambda a: a["name"].lower())}

    def _edit_tags(self, change) -> dict:
        def checked(config):
            change(config)
            tags.Tagger.from_config(config)  # 写错了在这里就抛出来，不会存进配置

        self._edit(checked)
        return self.tags()

    def add_tag_app(self, app: str, title: str, name: str) -> dict:
        """同一个软件、同样的标题只留一条：再加一次就是换一套。"""
        app, title = app.strip().lower(), title.strip()

        def change(config):
            rows = [r for r in config.get("tag_apps") or [] if (r["app"], (r.get("title") or "").lower()) != (app, title.lower())]
            config["tag_apps"] = [*rows, {"app": app, **({"title": title} if title else {}), "set": name}]

        return self._edit_tags(change)

    def drop_tag_app(self, index: int) -> dict:
        return self._edit_tags(lambda c: c["tag_apps"].pop(int(index)))

    def save_tag_set(self, key: str, title: str, moving: bool, labels: list) -> dict:
        """改一套标签；key 是空的就新建一套。"""
        def change(config):
            sets = config.setdefault("tag_sets", {})
            k = key or next(f"set{i}" for i in range(1, 1000) if f"set{i}" not in sets)
            new = {"labels": [{"name": str(r["name"]).strip(), "where": r["where"]} for r in labels]}
            if k not in tags.builtin_sets():
                new.update(title=title.strip() or k, moving=bool(moving))
            sets[k] = new

        return self._edit_tags(change)

    def drop_tag_set(self, key: str) -> dict:
        """删掉自己加的一套（用它的软件也不再标）；自带的则恢复成默认。"""
        def change(config):
            config.get("tag_sets", {}).pop(key, None)
            if key not in tags.builtin_sets():
                config["tag_apps"] = [r for r in config.get("tag_apps") or [] if r["set"] != key]

        return self._edit_tags(change)


RUN_KEY = r"Software\Microsoft\Windows\CurrentVersion\Run"  # 当前用户登录时启动的程序


def autostart_command() -> str:
    """开机时运行的命令。那时的当前文件夹不是 glance 文件夹，所以先换过去。"""
    python = Path(sys.executable).with_name("pythonw.exe")
    code = f"import os,runpy;os.chdir({str(Path.cwd())!r});runpy.run_module('glance',run_name='__main__')"
    command = f'"{python}" -c "{code}" gui --tray'
    if len(command) > 260 or '"' in code:
        raise ValueError(tr("Glance 所在的文件夹路径过长或含有特殊字符，无法设置开机启动", "The GLANCE folder path is too long or has special characters for starting with Windows"))
    return command


def autostart_on() -> bool:
    if sys.platform != "win32":
        return False
    import winreg

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            return winreg.QueryValueEx(key, "Glance")[0] == autostart_command()
    except (OSError, ValueError):
        return False


def set_autostart(on: bool) -> None:
    import winreg

    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
        if on:
            winreg.SetValueEx(key, "Glance", 0, winreg.REG_SZ, autostart_command())
        else:
            try:
                winreg.DeleteValue(key, "Glance")
            except FileNotFoundError:
                pass


def _total_mb() -> int | None:
    """这台电脑一共多少内存。"""
    if sys.platform != "win32":
        return None
    kb = ctypes.c_ulonglong()
    ok = ctypes.windll.kernel32.GetPhysicallyInstalledSystemMemory(ctypes.byref(kb))
    return kb.value // 1024 if ok else None


class _Memory(ctypes.Structure):
    """PROCESS_MEMORY_COUNTERS_EX2。private_ws 是任务管理器里显示的那个数。"""

    _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [
        (n, ctypes.c_size_t) for n in ("peak_ws", "ws", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "pagefile", "peak_pagefile",
                                       "private", "private_ws")] + [("shared", ctypes.c_uint64)]


class _Process(ctypes.Structure):
    _fields_ = [("size", ctypes.c_uint32), ("usage", ctypes.c_uint32), ("pid", ctypes.c_uint32), ("heap", ctypes.c_size_t),
                ("module", ctypes.c_uint32), ("threads", ctypes.c_uint32), ("parent", ctypes.c_uint32), ("priority", ctypes.c_long),
                ("flags", ctypes.c_uint32), ("exe", ctypes.c_wchar * 260)]


def descendants(parents: dict[int, int], root: int) -> set[int]:
    """root 和它开的所有进程（一层层往下）。parents：进程编号 -> 谁开的它。"""
    found, more = {root}, {root}
    while more:
        more = {pid for pid, parent in parents.items() if parent in more} - found
        found |= more
    return found


def _tree_mb() -> int | None:
    """Glance 一共占了多少内存：界面、它的 WebView2、看屏幕的进程加起来。"""
    if sys.platform != "win32":
        return None
    k = ctypes.WinDLL("kernel32")
    k.CreateToolhelp32Snapshot.restype = k.OpenProcess.restype = ctypes.c_void_p
    k.CloseHandle.argtypes = [ctypes.c_void_p]
    k.Process32FirstW.argtypes = k.Process32NextW.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    k.K32GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
    snap, parents = k.CreateToolhelp32Snapshot(2, 0), {}  # 2 = 列出进程
    entry = _Process(size=ctypes.sizeof(_Process))
    ok = k.Process32FirstW(snap, ctypes.byref(entry))
    while ok:
        parents[entry.pid] = entry.parent
        ok = k.Process32NextW(snap, ctypes.byref(entry))
    k.CloseHandle(snap)
    total = 0
    for pid in descendants(parents, os.getpid()):
        h = k.OpenProcess(0x1000, False, pid)  # 0x1000 = 只查有限的信息
        if not h:
            continue
        mem = _Memory(cb=ctypes.sizeof(_Memory))
        if k.K32GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb):
            total += mem.private_ws
        else:  # 老一点的 Windows 没有 private_ws
            mem.cb = 8 + 8 * ctypes.sizeof(ctypes.c_size_t)
            if k.K32GetProcessMemoryInfo(h, ctypes.byref(mem), mem.cb):
                total += mem.ws
        k.CloseHandle(h)
    return round(total / 2**20) or None


# ---- 窗口和托盘 ----

def eye_icon(status: str, size: int = 64):
    """托盘图标：睁眼 = 正在看，闭眼 = 暂停，叹号 = 出问题了。底色块让它在深浅任务栏上都看得清。"""
    from PIL import Image, ImageDraw

    k = 4  # 先画大再缩小，边缘才平滑
    n = size * k
    img = Image.new("RGBA", (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    color = {ON: "#0b6789", STARTING: "#0b6789", ERROR: "#a34a00"}.get(status, "#52606d")
    d.rounded_rectangle((0, 0, n - 1, n - 1), n // 5, fill=color)
    w = n // 13
    if status in (OFF, STOPPING):
        d.arc((n * 0.12, n * 0.05, n * 0.88, n * 0.62), 20, 160, "white", w)
        for x1, y1, x2, y2 in ((0.30, 0.60, 0.23, 0.74), (0.50, 0.63, 0.50, 0.80), (0.70, 0.60, 0.77, 0.74)):
            d.line((n * x1, n * y1, n * x2, n * y2), "white", w)
    else:
        # 两段圆弧拼成的杏仁形
        d.arc((n * 0.02, n * 0.24, n * 0.98, n * 1.20), 212, 328, "white", w)
        d.arc((n * 0.02, n * -0.20, n * 0.98, n * 0.76), 32, 148, "white", w)
        if status == ERROR:
            d.line((n * 0.5, n * 0.36, n * 0.5, n * 0.52), "white", w)
            d.ellipse((n * 0.46, n * 0.57, n * 0.54, n * 0.65), "white")
        else:
            d.ellipse((n * 0.37, n * 0.35, n * 0.63, n * 0.61), "white")
    return img.resize((size, size), Image.LANCZOS)


def status_line(status: str, full: bool, error: str = "") -> str:
    if status == OFF:
        return tr("已暂停", "Paused")
    if status == ERROR:
        return tr("运行出错", "Something went wrong")
    if status == STOPPING:
        return tr("正在停止", "Stopping")
    if status == STARTING:
        return tr("正在恢复", "Recovering") if error else tr("正在启动", "Starting")
    return tr("正在观察 · 满载档", "Watching · full power") if full else tr("正在观察 · 日常档", "Watching · everyday")


def to_front(hwnd: int, user32=None) -> None:
    """把窗口放到最前面。Windows 常常不许后台程序抢焦点，所以先置顶一下再取消：抢不到焦点，至少也不会被挡住。"""
    user32 = user32 or ctypes.windll.user32
    handle = ctypes.c_void_p(hwnd)
    for after in (-1, -2):  # HWND_TOPMOST、HWND_NOTOPMOST
        user32.SetWindowPos(handle, ctypes.c_void_p(after), 0, 0, 0, 0, 0x13)  # 不改大小、不移动、不激活
    user32.SetForegroundWindow(handle)


class _OnlyOne:
    """只开一个界面：再双击一次 start.bat，就把已经开着的窗口叫出来。"""

    def __init__(self):
        self._k = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k.CreateEventW.restype = ctypes.c_void_p
        self._k.CreateEventW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_wchar_p]
        self._k.SetEvent.argtypes = [ctypes.c_void_p]
        self._k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        self._event = self._k.CreateEventW(None, False, False, "Local\\GlanceGuiShow")
        self.first = ctypes.get_last_error() != 183  # 183 = 已经有了

    def call_other(self) -> None:
        ctypes.windll.user32.AllowSetForegroundWindow(ctypes.c_uint32(-1))  # 刚双击的是这个进程，把「可以到最前面」让给已经开着的那个
        self._k.SetEvent(self._event)

    def on_call(self, show) -> None:
        def wait():
            while self._k.WaitForSingleObject(self._event, 0xFFFFFFFF) == 0:
                show()

        threading.Thread(target=wait, name="gui-show", daemon=True).start()


WEBVIEW2_URL = "https://go.microsoft.com/fwlink/p/?LinkId=2124703"  # 和安装程序里的是同一个


def has_webview2() -> bool:
    """电脑上有没有 WebView2（显示网页的系统组件）。没有时 pywebview 会悄悄改用老 IE 的引擎，界面在里面是坏的。"""
    try:
        from webview.platforms import winforms

        return bool(winforms.is_chromium)
    except (ImportError, AttributeError):  # 问不出来：照常打开，真有问题 pywebview 自己会报
        return True


def ask_for_webview2() -> None:
    """说清楚少了什么，问要不要打开微软的下载页。"""
    text = tr("Glance 的窗口需要微软的 WebView2，这台电脑上没有（多见于 Windows 10）。\n\n要打开微软的下载页吗？装好后再打开 Glance。",
              "The Glance window needs Microsoft WebView2, which is missing on this PC (mostly on Windows 10).\n\n"
              "Open Microsoft's download page? Start Glance again after installing it.")
    if ctypes.windll.user32.MessageBoxW(None, text, picker.TITLE, 0x24) == 6:  # 0x24 = 问号图标，「是」和「否」；6 = 点了「是」
        os.startfile(WEBVIEW2_URL)


def run(hidden: bool = False) -> None:
    import pystray
    import webview

    one = _OnlyOne()
    if not one.first:
        one.call_other()
        return
    if not has_webview2():
        return ask_for_webview2()
    ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("Glance.Gui")  # 任务栏上不和别的 Python 程序合在一起
    state = {"quit": False, "told": False, "again": False, "offered": ""}
    engine = Engine(child_command())
    api = Api(engine)
    html = Path(__file__).with_name("gui.html").read_text(encoding="utf-8")
    window = webview.create_window(picker.TITLE, html=html, js_api=api, width=1016, height=800, min_size=(860, 600), hidden=hidden)

    def show():
        window.show()
        if window.native is None:  # 窗口还没建好
            return
        hwnd = window.native.Handle.ToInt64()
        if ctypes.windll.user32.IsIconic(ctypes.c_void_p(hwnd)):  # 只在最小化时还原，不然最大化的窗口会变小
            window.restore()
        to_front(hwnd)

    def closing():
        # 点 × 默认只是收起来；设成完全退出、从托盘退出、或者 Windows 正在关机时才真的关
        if state["quit"] or gui_option(_config(), "on_close") == QUIT or ctypes.windll.user32.GetSystemMetrics(0x2000):
            return True
        window.hide()
        if not state["told"] and engine.status == ON:
            state["told"] = True
            tray.notify(tr("Glance 仍在后台运行。如需暂停或退出，请使用右下角的眼睛图标。", "Glance is still watching. Use the eye icon to pause or quit."), picker.TITLE)
        return False

    def leave():
        state["quit"] = True
        window.destroy()

    def relaunch():
        state["again"] = True
        threading.Timer(0.3, leave).start()  # 先让网页收到回答，再关窗口

    def updates():
        """自动检查更新：打开后过一会儿一次，之后每天一次。只提醒，不自己装。"""
        time.sleep(10)
        while True:
            if gui_option(_config(), "check_updates"):
                api._updater.check()
                new = api._updater.version
                if api._updater.status == update.AVAILABLE and state["offered"] != new:
                    state["offered"] = new
                    tray.notify(tr("有新版本，可在「设置」页更新。", "A new version is available. Update it on the Settings page."), picker.TITLE)
            time.sleep(UPDATE_EVERY)

    def full() -> bool:
        return api.state()["full"]

    def running() -> bool:
        return engine.status in (ON, STARTING)

    def line() -> str:
        return tr("正在等显示器接回来", "Waiting for the monitor") if engine.waiting else status_line(engine.status, full(), engine.error)

    Item = pystray.MenuItem
    tray = pystray.Icon("glance", eye_icon(OFF), picker.TITLE, pystray.Menu(
        Item(lambda i: line(), None, enabled=False),
        pystray.Menu.SEPARATOR,
        Item(lambda i: tr("暂停", "Pause") if running() else tr("开始", "Start watching"), lambda: api.toggle()),
        Item(lambda i: tr("满载档", "Full power"), lambda: api.set_full(not full()), checked=lambda i: full()),
        Item(lambda i: tr("AI 自动", "AI Auto"), lambda: api.set_auto(not api.state()["auto"]), checked=lambda i: api.state()["auto"]),
        Item(lambda i: tr("打开主窗口", "Open window"), lambda: show(), default=True),
        Item(lambda i: tr("退出 Glance", "Quit Glance"), lambda: leave()),
    ))

    def changed():
        tray.icon = eye_icon(engine.status)
        tray.title = f"Glance · {line()}"
        tray.update_menu()

    window.events.closing += closing
    engine.on_change = api._changed = changed
    api._relaunch = relaunch
    tray.run_detached()
    one.on_call(show)
    threading.Thread(target=updates, name="gui-update-daily", daemon=True).start()
    try:
        if api._saved():  # 第一次用时先不看，让人先挑要屏蔽的软件
            engine.start()
    except (ValueError, OSError):  # 配置文件坏了：界面上会写出来
        pass
    icon = Path(tempfile.gettempdir()) / "glance-eye.ico"  # 窗口图标只收文件
    eye_icon(ON).save(icon)
    try:
        webview.start(gui="edgechromium", icon=str(icon))
    finally:
        engine.on_change = lambda: None
        engine.close()
        tray.stop()
    if state["again"]:  # 等这边退干净，再用 start.bat 打开新版本：需要的库变了，它会先装好
        subprocess.Popen(["cmd", "/c", "timeout", "/t", "2", "&", str(update.ROOT / "start.bat")], cwd=update.ROOT, creationflags=subprocess.CREATE_NEW_CONSOLE)


def _config() -> dict:
    """配置文件的内容；读不了时当作空的（界面上会写出原因）。"""
    try:
        return selection.read_config()
    except (ValueError, OSError):
        return {}


def main() -> int:
    if sys.platform != "win32":
        print(tr("图形界面现在只支持 Windows", "The window is Windows only for now"))
        return 1
    try:
        run(hidden="--tray" in sys.argv)
    except Exception as e:  # pythonw 没有黑窗口，不弹出来就什么都看不到
        ctypes.windll.user32.MessageBoxW(None, f"{type(e).__name__}: {e}", picker.TITLE, 0x10)
        return 1
    return 0
