"""内置插件 builtin:scene：一直看着屏幕，随时知道「当前局面」，并回答 glance ask 的提问。

默认关闭。配置示例（glance-config.json 的 plugins 里）：

    {"name": "builtin:scene", "enabled": true, "options": {"provider": "ollama", "model": "qwen3.5:4b"}}

怎么工作：
- 一轮一轮地看：每轮在 window_s 秒（默认 2 秒）里截最多 frames 张图（默认 4 张，画面没变就少截；长边 image_side 默认 1024），
  连同这段时间的文字、图标、窗口切换事件，和上一次的局面一起交给看图模型，让它说出现在的局面。
- 局面有实质变化时发 scene 事件；插件可以用 ctx.scene() 随时读最新局面。局面只放在内存里，保留最近几分钟。
- 画面和事件都没变化时跳过这一轮，而且越等越久（1、2、4……秒，最多 idle_max_s）；
  前台窗口一换（focus 事件）立刻开始新一轮。
- 调用频率和花费遵守档位和预算（tier 等，和 builtin:model 一样），记在同一个 model-usage.jsonl 里。
- glance ask "问题"：用最新局面、最近的文字和最新一帧回答，不需要你截图。
  只在本机 127.0.0.1 上开一个端口，端口号和口令写在 <日志文件夹>/glance-ask.json，退出时删掉。
- 省上下文：说明和回答格式放在系统提示词里，每次一字不差（本机模型可以复用算好的部分）；
  一模一样的事件合成一条「……（×3）」；Ollama 的上下文长度固定为 num_ctx（默认 8192）。
  每次用了多少 token 记在 model-usage.jsonl，退出时显示平均值。
- 不写任何具体游戏或软件的逻辑；提示词在配置里可以改（prompt、ask_prompt）。
- 游戏模式（game）：大模型和游戏抢同一块显卡会让游戏掉帧。列在 game.apps 里的程序在前台时：
  mode "slow"（默认）= 每 every_s 秒（默认 45）才描述一次，可以换成小模型（game.model，如 qwen3.5:4b）；
  mode "off" = 不调用模型，AI 靠不用显卡的信号（前台程序、屏幕文字、画面标签、视角/移动）了解情况。
  进入游戏模式时把平时用的本机大模型从显存里卸载。glance ask 照常回答（有 game.model 时用它）。

    "options": {"model": "qwen3.5:27b", "game": {"apps": ["game.exe"], "mode": "slow", "model": "qwen3.5:4b"}}
"""

import collections
import http.server
import json
import re
import secrets
import threading
import time
from pathlib import Path

from .i18n import tr
from .mask import mask
from .model_plugin import MAX_SIDE, Model, USAGE_FILE, changed_fraction, encode_jpeg, thumb

FRAMES = 4  # 每轮最多送几张图
WINDOW = 2.0  # 每轮在这么多秒里截图
IDLE_MAX = 30.0  # 画面不动时，两轮之间最多等这么多秒
MIN_CHANGE = 0.02  # 两张图变化面积小于 2% 算没变
KEEP_MINUTES = 5.0  # 局面保留这么多分钟（给 glance ask 当上下文）
EVENT_LINES = 40  # 每轮最多写进提示词这么多条事件（一模一样的合成一条）
IMAGE_SIDE = MAX_SIDE  # 送给模型的图长边缩到这么多像素（默认 1024，和以前一样；为了看清小字不调小）
ASK_FILE = "glance-ask.json"
WATCH = ("text", "icon", "focus", "window", "rule", "digest", "label", "motion", "trend")  # 订阅的事件
GAME_EVERY = 45.0  # 游戏模式 slow：两次描述之间至少隔这么多秒
GAME_MODES = ("slow", "off")

# 提示词按界面语言选：英文界面时模型也用英文回答


def default_prompt() -> str:
    return tr("你在实时观察用户的电脑屏幕。下面是最近几秒按时间顺序截的图（可能没有图），以及这段时间检测到的事件。"
              "请判断现在的局面：在哪个程序、哪个界面、用户在做什么、刚刚发生了什么。",
              "You are watching the user's computer screen in real time. Below are screenshots from the last few seconds "
              "in time order (there may be none) and the events detected during that time. Work out the current scene: "
              "which program, which screen, what the user is doing, and what just happened.")


def answer_format() -> str:
    return tr('只用 JSON 回答，不要写别的内容：{"same": 和上一次的局面相比没有实质变化时为 true，否则为 false, '
              '"summary": "一两句话描述现在的局面", "changes": "刚刚发生了什么变化，没有就写空字符串"}',
              'Answer in JSON only, nothing else: {"same": true if nothing important changed since the previous scene, '
              'otherwise false, "summary": "one or two sentences describing the current scene", '
              '"changes": "what just changed, or an empty string"}')


def default_ask_prompt() -> str:
    return tr("你在实时观察用户的电脑屏幕。根据下面的局面记录、最近的屏幕文字和最新的截图，简短地回答用户的问题。",
              "You are watching the user's computer screen in real time. Using the scene history, recent screen text "
              "and the latest screenshot below, answer the user's question briefly.")


def parse_scene(text: str) -> tuple[bool, str, str]:
    """从模型的回答里取出 (same, summary, changes)。不是 JSON 时把整段当成 summary。"""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            if isinstance(data, dict) and data.get("summary"):
                return bool(data.get("same")), str(data["summary"]).strip(), str(data.get("changes") or "").strip()
        except json.JSONDecodeError:
            pass
    # 像 JSON 但不合法（比如字幕里的引号没转义、回答被截断）：按字段名一段段取出来
    summary = _field(text, "summary")
    if summary:
        same = re.search(r'"same"\s*:\s*(true|false)', text)
        return bool(same and same.group(1) == "true"), summary, _field(text, "changes")
    return False, " ".join(text.split()), ""


def _field(text: str, name: str) -> str:
    """从不合法的 JSON 里取 "name": "……" 的值：到下一个 "字段": 或结尾的 } 为止；被截断时取到最后。"""
    m = re.search(rf'"{name}"\s*:\s*"(.*?)(?:"\s*(?:,\s*"\w+"\s*:|}}|$)|$)', text, re.S)
    return " ".join(m.group(1).split()) if m else ""


def dedupe(lines: list[str], limit: int = EVENT_LINES) -> list[str]:
    """一模一样的行合成一条（放在最后一次出现的位置，后面写「（×n）」），只留最新的 limit 条。"""
    counts: dict[str, int] = {}
    for line in lines:
        counts[line] = counts.get(line, 0) + 1
    last = {line: i for i, line in enumerate(lines)}
    out = [line + (tr("（×{n}）", " (x{n})", n=counts[line]) if counts[line] > 1 else "")
           for line in sorted(last, key=last.get)]
    return out[-limit:]


def describe(event: dict) -> str:
    kind = event.get("type")
    app = event.get("app") or ""
    if kind == "text":
        return tr("{k}（{a}）：{t}", "{k} ({a}): {t}", k=event.get("tag") or tr("文字", "Text"), a=app or "?", t=event.get("text", ""))
    if kind == "icon":
        if event.get("state") == "appear":
            return tr("图标 {n} 出现", "Icon {n} appeared", n=event.get("name", ""))
        return tr("图标 {n} 消失", "Icon {n} disappeared", n=event.get("name", ""))
    if kind == "focus" and event.get("moved"):
        return str(event.get("text", ""))
    if kind == "focus":
        return tr("切换到 {a}", "Switched to {a}", a=app) + (tr("：{t}", ": {t}", t=event["title"]) if event.get("title") else "")
    if kind == "rule":
        return tr("规则 {n}：{t}", "Rule {n}: {t}", n=event.get("name", ""), t=event.get("text", ""))
    if kind == "label":
        return tr("画面像：{n}", "Screen looks like: {n}", n=event.get("name", ""))
    if kind in ("digest", "motion", "trend"):
        return str(event.get("text", ""))
    if kind == "window":
        if event.get("moved"):
            return tr("窗口 {a} 移到屏幕{n}", "Window {a} moved to screen {n}", a=app, n=event.get("screen"))
        return tr("窗口 {a} 出现在屏幕{n}", "Window {a} appeared on screen {n}", a=app, n=event.get("screen"))
    return kind or "?"


class ScenePlugin:
    """builtin:scene。options 见模块说明和 README。"""

    PLUGIN = {"name": "builtin:scene", "events": list(WATCH)}

    def __init__(self, options: dict, log_dir: Path, post=None, start_thread: bool = True, ask: bool | None = None):
        self.usage_path = log_dir / USAGE_FILE
        options = dict(options)
        game = options.pop("game", None) or {}
        if not isinstance(game, dict):
            raise ValueError(tr("builtin:scene 的 game 要写成 {\"apps\": [...], ...}", "builtin:scene's game must be {\"apps\": [...], ...}"))
        self.model = Model(options, "local", post, self.usage_path)
        apps = game.get("apps") or []
        self.game_apps = {str(a).lower() for a in (apps if isinstance(apps, list) else [apps])}
        self.game_mode = str(game.get("mode", "slow"))
        if self.game_mode not in GAME_MODES:
            raise ValueError(tr("builtin:scene 的 game.mode 只能是 slow 或 off", "builtin:scene's game.mode must be slow or off"))
        self.game_every = max(float(game.get("every_s", GAME_EVERY)), 1.0)
        self.game_model = Model({**options, "model": game["model"]}, "local", post, self.usage_path) if game.get("model") else None
        self.in_game = False  # 现在是不是游戏模式
        self.last_call = -1e9  # 上一次描述的时刻（monotonic），游戏模式 slow 用
        self.prompt = str(options.get("prompt") or default_prompt())
        self.ask_prompt = str(options.get("ask_prompt") or default_ask_prompt())
        self.frames = max(int(options.get("frames", FRAMES)), 1)
        self.image_side = max(int(options.get("image_side", IMAGE_SIDE)), 64)
        self.window = float(options.get("window_s", WINDOW))
        self.idle_max = float(options.get("idle_max_s", IDLE_MAX))
        self.min_change = float(options.get("min_change", MIN_CHANGE))
        self.keep = float(options.get("keep_minutes", KEEP_MINUTES)) * 60
        self.ask_enabled = bool(options.get("ask", True)) if ask is None else ask
        self.ask_port = int(options.get("ask_port", 0))
        self.ask_file = log_dir / ASK_FILE
        self.start_thread = start_thread
        self.ctx = None
        self.scenes: collections.deque = collections.deque()  # 最近几分钟的局面（scene 事件 dict）
        self.app = ""  # 前台程序
        self.screen: int | None = None  # 前台窗口所在的屏幕
        self.idle = 0.0  # 现在两轮之间等几秒
        self.last_thumb = None  # 上一轮最后一张图的缩略图
        self.rounds = self.calls = 0
        self.tokens_in = self.latency_ms = 0  # 加起来，退出时算平均
        self._events: list[dict] = []
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._server = None

    # ---- 插件接口 ----

    def setup(self, ctx) -> None:
        self.ctx = ctx
        ctx.log.info(self.model.privacy_note(True, tr("局面插件", "Scene plugin")))
        self.model.load_usage(ctx)
        self.model.warm_up_in_background(ctx)
        if self.ask_enabled:
            self._start_ask_server()
        if self.start_thread:
            self._thread = threading.Thread(target=self._loop, name="scene", daemon=True)
            self._thread.start()

    def on_event(self, event: dict) -> None:
        with self._lock:
            if event.get("type") == "focus":
                self.app = event.get("app") or ""
                self.screen = event.get("screen")
            # 「刚发生了什么」只用 normal 及以上的事件；low 的由事件层的 digest 摘要代替，提示词短一些
            if event.get("priority") != "low" or event.get("type") == "digest":
                self._events.append(event)
                del self._events[:-200]  # 积压太多只留最新的
        if event.get("type") == "focus":
            self._wake.set()  # 换了窗口：马上开始新一轮

    def shutdown(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(5)
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            try:
                self.ask_file.unlink()
            except OSError:
                pass
        if self.ctx is not None and self.rounds:
            self.ctx.log.info(tr("局面插件：看了 %d 轮，调用模型 %d 次", "Scene plugin: %d rounds, %d model calls"), self.rounds, self.calls)
            if self.calls:
                self.ctx.log.info(tr("局面插件：平均每次输入 %d token，%.1f 秒", "Scene plugin: on average %d input tokens, %.1f s per call"),
                                  self.tokens_in // self.calls, self.latency_ms / self.calls / 1000)

    # ---- 局面循环 ----

    def _loop(self) -> None:
        while not self._stop.is_set():
            waited = self.step()
            if waited > 0:
                self._wake.wait(waited)
                self._wake.clear()

    def _game_check(self) -> bool:
        """前台是不是游戏；刚进入/离开游戏模式时写一行提示，进入时卸载平时的本机大模型。"""
        with self._lock:
            app = self.app
        in_game = bool(self.game_apps) and app.lower() in self.game_apps
        if in_game != self.in_game:
            self.in_game = in_game
            if in_game:
                what = (tr("暂停画面描述", "scene paused") if self.game_mode == "off" else
                        tr("每 {s:g} 秒描述一次，用 {m}", "a scene every {s:g} s with {m}", s=self.game_every,
                           m=(self.game_model or self.model).key))
                self.ctx.log.info(tr("局面插件：%s 在前台，游戏模式（%s）", "Scene plugin: %s in front, game mode (%s)"), app, what)
                if self.model.provider.local and (self.game_mode == "off" or self.game_model is not None):
                    try:
                        self.model.provider.unload()  # 让出显存给游戏
                    except Exception as e:
                        self.ctx.log.warning(tr("卸载 %s 失败：%s", "Unloading %s failed: %s"), self.model.key, e)
            else:
                self.ctx.log.info(tr("局面插件：离开游戏，恢复平时的画面描述", "Scene plugin: left the game, normal scenes again"))
        return in_game

    def current_model(self) -> Model:
        return self.game_model if self.in_game and self.game_model is not None else self.model

    def step(self, sleep=None) -> float:
        """看一轮。返回下一轮之前要等几秒（测试里直接调用它）。"""
        sleep = sleep or self._sleep
        if self._game_check():
            if self.game_mode == "off":  # 不调用模型；积压的事件丢掉，离开游戏后从新的开始
                with self._lock:
                    self._events = []
                return 5.0
            left = self.game_every - (time.monotonic() - self.last_call)
            if left > 0:
                return left
        self.rounds += 1
        frames = self._collect_frames(sleep)
        with self._lock:
            events, self._events = self._events, []
        if events and not frames:  # 画面没变但有新事件：带上现在这一帧
            img = self.ctx.grab(screen=self.screen) if self.screen else self.ctx.grab()
            frames = [img] if img is not None else []
        if not frames and not events:  # 画面和事件都没变：放慢
            self.idle = min(max(self.idle * 2, 1.0), self.idle_max)
            return self.idle
        self.idle = 0.0
        now = self.ctx.now()
        model = self.current_model()
        if not model.usable(self.ctx, now):
            with self._lock:  # 这些事件留到下一轮
                self._events = events + self._events
            return 1.0
        result = model.call(self.ctx, self._scene_prompt(events), [encode_jpeg(f, self.image_side) for f in frames],
                            system=self._scene_system())
        self.calls += 1
        self.last_call = time.monotonic()
        if result is None:
            return 0.0
        text, latency, _ = result
        self.tokens_in += model.last_tokens[0]
        self.latency_ms += latency
        same, summary, changes = parse_scene(text)
        summary, changes = mask(summary), mask(changes)  # 留着给下一轮提示词和 glance ask 用
        prev = self.latest()
        if prev is not None and (same or summary == prev["summary"]):
            return 0.0
        scene = {"summary": summary, "app": self.app, "changes": changes,
                 "model": model.key, "latency_ms": latency, "input_tokens": model.last_tokens[0]}
        self.ctx.emit("scene", **scene)
        self._remember({**scene, "ts": self.ctx.now()})
        return 0.0

    def _collect_frames(self, sleep) -> list:
        """在 window_s 秒里截最多 frames 张图，只留和前一张明显不同的。第一张就和上一轮一样时不再截。"""
        frames = []
        gap = self.window / self.frames
        for i in range(self.frames):
            if i:
                sleep(gap)
                if self._stop.is_set():
                    break
            img = self.ctx.grab(screen=self.screen) if self.screen else self.ctx.grab()
            if img is None:
                break
            small = thumb(img)
            if self.last_thumb is not None and changed_fraction(small, self.last_thumb) < self.min_change:
                if i == 0:
                    break  # 画面和上一轮一样
                continue
            self.last_thumb = small
            frames.append(img)
        return frames

    def _sleep(self, seconds: float) -> None:
        self._stop.wait(seconds)

    def _scene_system(self) -> str:
        """每轮都一样的部分：说明 + 回答格式。"""
        return self.prompt + "\n\n" + answer_format()

    def _scene_prompt(self, events: list[dict]) -> str:
        """每轮变化的部分：上一次的局面、前台程序、这段时间的事件。"""
        prev = self.latest()
        prev_text = prev["summary"] if prev else tr("（还没有）", "(none yet)")
        parts = [tr("上一次的局面：{p}", "Previous scene: {p}", p=prev_text)]
        if self.app:
            parts.append(tr("前台程序：{a}", "Foreground program: {a}", a=self.app))
        lines = dedupe([describe(e) for e in events])
        parts += ["", tr("这段时间的事件：", "Events during this time:"), *(lines or [tr("（没有）", "(none)")])]
        return "\n".join(parts)

    def latest(self) -> dict | None:
        with self._lock:
            return dict(self.scenes[-1]) if self.scenes else None

    def _remember(self, scene: dict) -> None:
        with self._lock:
            self.scenes.append(scene)
            while self.scenes and self.scenes[0]["ts"] < scene["ts"] - self.keep:
                self.scenes.popleft()

    # ---- glance ask ----

    def ask(self, question: str) -> dict:
        """回答一个问题。返回 {"answer": ...} 或 {"error": ...}。"""
        ctx = self.ctx
        question = question.strip()
        if not question:
            return {"error": tr("问题是空的", "The question is empty")}
        now = ctx.now()
        self._game_check()
        model = self.current_model()  # 游戏模式下有 game.model 时用它，不去加载大模型
        if now < model.pause_until or model.budget.exhausted(now):
            model.usable(ctx, now)  # 额度用完时顺便发 model_budget_reached
            return {"error": tr("{k} 现在不能调用（今天的额度用完了，或者刚刚调用失败）",
                                "{k} can't be called right now (today's limit is reached, or a call just failed)", k=model.key)}
        with self._lock:
            scenes = list(self.scenes)[-10:]
        parts = []
        if scenes:
            parts.append(tr("最近的局面（旧的在前）：", "Recent scenes (oldest first):"))
            parts += [f"- {s['summary']}" + (tr("（变化：{c}）", " (changes: {c})", c=s["changes"]) if s.get("changes") else "")
                      for s in scenes]
        else:
            parts.append(tr("（还没有局面记录）", "(no scenes yet)"))
        texts = dedupe([f"{e.get('app') or '?'}{tr('：', ': ')}{e.get('text', '')}" for e in ctx.recent("text", 60)])
        if texts:
            parts += ["", tr("最近 60 秒屏幕上的文字：", "Screen text in the last 60 seconds:"), *texts]
        parts += ["", tr("用户的问题：{q}", "The user's question: {q}", q=question)]
        img = ctx.grab(screen=self.screen) if self.screen else ctx.grab()
        result = model.call(ctx, "\n".join(parts), [encode_jpeg(img, self.image_side)] if img is not None else None,
                            system=self.ask_prompt)
        if result is None:
            return {"error": tr("调用 {k} 失败，详情见 Glance 窗口", "Calling {k} failed; see the GLANCE window for details", k=model.key)}
        text, latency, cost = result
        text = mask(text)  # 模型看的是图，可能把验证码念出来；这条回答不经过事件就直接返回
        ctx.emit("model", text=text, trigger="ask", question=question, provider=model.provider.name,
                 model=model.provider.model, latency_ms=latency, cost_usd=round(cost, 6))
        return {"answer": text}

    def _start_ask_server(self) -> None:
        token = secrets.token_hex(16)
        plugin = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path != "/ask" or self.headers.get("X-Glance-Token") != token:
                    self.send_error(403)
                    return
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
                    out = plugin.ask(str(body.get("question", "")))
                except Exception as e:  # 不让一个坏请求弄崩 Glance
                    out = {"error": tr("出错了：{e}", "Something went wrong: {e}", e=e)}
                data = json.dumps(out, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        try:
            self._server = http.server.ThreadingHTTPServer(("127.0.0.1", self.ask_port), Handler)
        except OSError as e:
            self.ctx.log.warning(tr("glance ask 用不了：端口 %s 打不开（%s）", "glance ask unavailable: can't open port %s (%s)"), self.ask_port, e)
            return
        self._server.daemon_threads = True
        threading.Thread(target=self._server.serve_forever, name="scene-ask", daemon=True).start()
        self.ask_file.parent.mkdir(parents=True, exist_ok=True)
        self.ask_file.write_text(json.dumps({"port": self._server.server_address[1], "token": token}),
                                 encoding="utf-8")
