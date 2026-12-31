"""「状态行」：不用模型、不占显卡，把各个快速信号拼成一行「现在的情况」（v0.5）。

给 AI 读的，比如：

    now: game.exe — Block Game | looks like: 夜晚 (84%) | moving: forward for 3 s |
    just now: 视角向左转约 90° (2 s ago) | icons on screen: 生命值低 | text: 获得了 铁锭 / 按 E 打开背包

来源：前台程序和窗口标题（focus）、画面标签（builtin:labels）、视角/移动（builtin:motion）、
图标（icon）、规则（rule）、最近几秒屏幕上的字（text、uia）。都是已经有的事件，这里只是整理，几乎不花时间。
没有的部分就不写。
"""

from .repeats import once
from .trend import english
from .uia import SWITCH_ROLES

RECENT_S = 10.0  # 「刚刚」= 最近这么多秒
TEXT_LINES = 5  # 最多写几行屏幕文字
TEXT_CHARS = 60  # 每行最多几个字
CONTROLS = 8  # 状态行里最多写几个开关/勾选框
SURE = 0.9  # OCR 把握低于这个时写出百分比


def source_tag(e: dict) -> str:
    """一条事件从哪儿来、有多大把握（v0.5），如 " (ocr 72%)"。给 AI 分清事实和猜测：
    不标 = Windows 自己说的（前台程序、窗口标题）；uia = Windows 的控件信息（字是准的）；
    ocr = 从画面上认出来的字（把握不够时写百分比）；guess = 模型猜的；estimate = 从画面估算的（视角、移动）。"""
    kind = e.get("type")
    if kind == "text":
        c = e.get("confidence")
        return f" (ocr {round(float(c) * 100)}%)" if c is not None and float(c) < SURE else " (ocr)"
    if kind == "uia":
        return " (uia)"
    if kind in ("scene", "model"):
        return " (model guess)"
    if kind == "label":
        return " (guess)"
    if kind == "object":
        return " (detector guess)"
    if kind == "trend":
        return " (ocr)" if e.get("what") == "number" else " (estimate)"
    if kind == "motion":
        return " (estimate)"
    if kind == "icon" and e.get("score") is not None:
        return f" (image match {round(float(e['score']) * 100)}%)"
    return ""


def _ago(now: float, ts: float) -> str:
    return f"{max(int(now - ts), 0)} s ago"


def object_text(o: dict) -> str:
    """认出的一个东西：名字、把握、中心点（虚拟桌面坐标）。"""
    score = o.get("name_score") if o.get("named_by") and "name_score" in o else o.get("score")
    x, y, w, h = o["bbox"]
    return f"{o['name']} {round(float(score or 0) * 100)}% at ({x + w // 2},{y + h // 2})"


def _cut(text: str) -> str:
    text = " ".join(str(text).split())
    return text if len(text) <= TEXT_CHARS else text[:TEXT_CHARS - 1] + "…"


def state_line(ctx, focus: dict | None, label: dict | None) -> str:
    """拼出状态行。ctx 要有 now() 和 recent(type, seconds)（插件的 ctx 就有）。"""
    now = ctx.now()
    app = (focus or {}).get("app") or ""
    parts = []
    if focus:
        parts.append(f"now: {app or '?'}" + (f" — {focus['title']}" if focus.get("title") else ""))
    closed = [e for e in ctx.recent("focus", RECENT_S) if e.get("closed")]
    if closed:
        parts.append("just closed: " + "; ".join(f"{e['closed']} ({_ago(now, e.get('ts', now))})" for e in closed[-2:]))
    if label and (label.get("app") or app).lower() == app.lower():  # 标签是别的程序时贴的：已经过时
        parts.append(f"looks like: {label.get('name')} (guess {round(float(label.get('score') or 0) * 100)}%)")

    objects = ctx.recent("object", 300)
    if objects and objects[-1].get("names") and (objects[-1].get("app") or app).lower() == app.lower():
        parts.append(f"objects on the screen, any window (detector guess, {_ago(now, objects[-1].get('ts', now))}): " + ", ".join(
            object_text(o) for o in objects[-1].get("objects", [])[:TEXT_LINES * 2]))

    motions = ctx.recent("motion", 300)
    moving = None
    for e in motions:  # 最后一次 move_start 之后没有 move_stop = 还在走
        if e.get("kind") == "move_start":
            moving = e
        elif e.get("kind") == "move_stop":
            moving = None
    if moving is not None:
        parts.append(f"moving (estimate): {moving.get('direction')} for {max(int(now - moving.get('ts', now)), 1)} s")
    just = [e for e in motions if e.get("kind") != "move_start" and now - e.get("ts", 0) <= RECENT_S]
    if just:
        parts.append("just now (estimate): " + "; ".join(f"{e.get('text', '')} ({_ago(now, e.get('ts', now))})" for e in just[-3:]))

    trends = ctx.recent("trend", RECENT_S)
    if trends:
        parts.append("numbers and bars: " + "; ".join(f"{english(e)}{source_tag(e)} ({_ago(now, e.get('ts', now))})" for e in trends[-3:]))

    shown: dict[str, dict] = {}
    for e in ctx.recent("icon", 300):  # 出现了还没消失的图标
        if e.get("state") == "appear":
            shown[e.get("name", "")] = e
        else:
            shown.pop(e.get("name", ""), None)
    if shown:
        parts.append("icons on screen (image match): " + ", ".join(sorted(shown)))
    rules = [e for e in ctx.recent("rule", RECENT_S)]
    if rules:
        parts.append("rules: " + "; ".join(_cut(e.get("text") or e.get("name", "")) for e in rules[-3:]))

    controls = current_controls(ctx.recent("uia", 300) + ctx.recent("controls", 300), app)
    if controls:
        parts.append("controls (uia): " + ", ".join(f"{_cut(n)} [{st}]" for n, st in controls[-CONTROLS:]))

    texts, seen = [], set()
    recent = sorted(ctx.recent("text", RECENT_S) + ctx.recent("uia", RECENT_S), key=lambda e: e.get("ts", 0))
    # 只要前台程序的字；开关已经写在 controls 里
    recent = [e for e in recent if not (app and e.get("app") and e.get("app") != app) and not (e.get("role") in SWITCH_ROLES and e.get("state"))]
    for e in reversed(once(recent, TEXT_CHARS, now=True)):  # 新的优先，同样的字只写一次
        t = _cut(e.get("text", ""))
        if t and t not in seen:
            seen.add(t)
            texts.append((f"[{e['tag']}] " if e.get("tag") else "") + t + source_tag(e))
        if len(texts) >= TEXT_LINES:
            break
    if texts:
        parts.append("text: " + " / ".join(reversed(texts)))
    return " | ".join(parts) if parts else "now: nothing seen yet"


def current_controls(events: list, app: str) -> list[tuple[str, str]]:
    """最近读到的、app 里的开关/勾选框/单选框现在的状态：[(名字, 状态)]，按最后一次读到的先后排。
    单选框只列选中的那个（没选中的太多，没用）。events 里有 controls 事件时，最后一次它没提到的已经不在屏幕上，不列。"""
    last: dict[str, str] = {}
    for e in sorted(events, key=lambda e: e.get("ts", 0)):
        if e.get("type") == "controls":
            now = {c["name"]: c["state"] for c in e["controls"]} if (e.get("app") or "").lower() == app.lower() else {}
            last = {**{n: now[n] for n in last if n in now}, **now}
            continue
        if e.get("role") not in SWITCH_ROLES or not e.get("state") or not e.get("name"):
            continue
        if app and (e.get("app") or "").lower() != app.lower():
            continue
        last.pop(e["name"], None)
        last[e["name"]] = e["state"]
    return [(n, st) for n, st in last.items() if not st.startswith("not selected")]


# ---- 状态变了主动推送（v0.5）----



class StateWatch:
    """盯着几样「状态」：前台程序、窗口标题、画面标签、是不是在走。变了就给出一条很短的文字，给 MCP 推给 AI。

    不用模型、不占显卡，只看已经有的 focus / label / motion 事件。为了不刷屏（每条推送都会让 AI 回一轮）：
    - 变化后要稳住 settle_s 秒才推（切换程序后 1~2 秒才出新标签，这样能合成一条）；
    - 换了程序、但别的一直在变（游戏里走走停停）：最多等两倍 settle_s，先说换了程序，还没稳住的走动留到下一条；
    - 两次推送至少隔 min_gap_s 秒，中间的变化合在下一条里；
    - 变来变去又变回原样的，不推。

    开关/勾选框/单选框（UIA 读到的 uia 事件）：同一个程序里同名的控件状态变了才推（如 `Bluetooth: off (was on)`）；
    第一次读到的不推（切到窗口时会一下读到几十个）。
    """

    def __init__(self, settle_s: float = 2.0, min_gap_s: float = 5.0, title: bool = True, label_min_score: float = 0.6,
                 controls: bool = True):
        self.controls = controls
        self.known: dict[tuple, tuple] = {}  # (程序, 名字) -> (状态, 读到的时间)；状态 None = 同名的不止一个，不知道是哪个
        self.flips: dict[tuple, list] = {}  # 上次推送后变了的控件：(程序, 名字) -> [原来的状态, 现在的状态]
        self.closed: list[str] = []  # 上次推送后关掉了的窗口
        self.label_min_score = label_min_score  # 把握低于这个的标签不算换了（桌面上弹个通知就会在两个标签间翻）
        self.settle_s = settle_s
        self.min_gap_s = min_gap_s
        self.title = title
        self.now: dict = {"app": None, "title": None, "label": None, "label_app": None, "moving": None}
        self.sent: dict | None = None  # 上次推送时的状态；还没推过时是 None
        self.changed_at: float | None = None
        self.app_at = float("-inf")  # 前台程序最近一次换是什么时候
        self.sent_at = float("-inf")

    def _view(self, s: dict) -> tuple:
        label = s["label"] if s["label_app"] and s["app"] and s["label_app"].lower() == s["app"].lower() else None
        return (s["app"], s["title"] if self.title else None, label, s["moving"])

    def feed(self, event: dict) -> None:
        kind, ts = event.get("type"), float(event.get("ts") or 0)
        before = self._view(self.now)
        if kind == "focus":
            self.now["app"], self.now["title"] = event.get("app"), event.get("title")
            if event.get("closed"):  # 关窗口一定要说，哪怕前台又回到了上次推送时的样子
                self.closed.append(event["closed"])
                self.changed_at = ts
        elif kind == "label":
            if float(event.get("score") or 0) < self.label_min_score:
                return
            self.now["label"], self.now["label_app"] = event.get("name"), event.get("app")
        elif kind == "motion" and event.get("kind") == "move_start":
            self.now["moving"] = event.get("direction") or "forward"
        elif kind == "motion" and event.get("kind") == "move_stop":
            self.now["moving"] = None
        elif kind == "uia" and self.controls:
            self._control(event, ts)
            return
        else:
            return
        view = self._view(self.now)
        if view != before:
            self.changed_at = ts
        if view[0] != before[0]:
            self.app_at = ts

    def _control(self, event: dict, ts: float) -> None:
        state, name = event.get("state"), event.get("name")
        if event.get("role") not in SWITCH_ROLES or not state or not name:
            return
        key = ((event.get("app") or "").lower(), name)
        old = self.known.get(key)
        if old is not None and old[1] == ts:  # 同一次读到两个同名的：分不清，以后都不报这个名字
            self.known[key] = (None, ts)
            self.flips.pop(key, None)
            return
        self.known[key] = (state if old is None or old[0] is not None else None, ts)
        if old is None or old[0] is None or old[0] == state:
            return
        flip = self.flips.setdefault(key, [old[0], state])
        flip[1] = state
        self.changed_at = ts

    def _flips_text(self) -> str:
        # 拨过去又拨回来的不算；单选框只说选中了哪个（另一个变成「没选中」不用再说）
        done = [(k[1], a, b) for k, (a, b) in self.flips.items() if a != b and not b.startswith("not selected")]
        self.flips = {}
        return "; ".join(f"{n}: {b} (was {a})" for n, a, b in done[-5:])

    def current(self) -> str:
        """现在的状态（给刚连上的助手），还不知道前台时为空。"""
        cur = self._view(self.now)
        return describe_change(None, cur) if cur[0] else ""

    def tick(self, now: float) -> str | None:
        """到了该推的时候返回一行文字，否则 None。"""
        if self.changed_at is None or now - self.sent_at < self.min_gap_s:
            return None
        cur = self._view(self.now)
        old = self.sent
        if now - self.changed_at >= self.settle_s:
            self.changed_at = None
        elif cur[0] != (old[0] if old else None) and now - self.app_at >= 2 * self.settle_s:
            cur = (*cur[:3], old[3] if old else None)
        else:
            return None
        flips = self._flips_text()
        closed, self.closed = self.closed, []
        if cur[0] is None:  # 还不知道前台是什么
            return None
        text = describe_change(old, cur) if old is None or cur != old else ""  # 一样 = 变回了原样
        self.sent = cur
        if flips:
            text = f"{text} | {flips}" if text else flips
        if closed:
            text = "closed: " + "; ".join(closed[-3:]) + (f" | {text}" if text else "")
        if not text:  # 只是标签没了：记下，不推
            return None
        self.sent_at = now
        return text


def describe_change(old: tuple | None, cur: tuple) -> str:
    """如 `switched to chrome.exe — GitHub (was explorer.exe) | looks like: menu (was: game) | stopped moving`。"""
    app, title, label, moving = cur
    o_app, o_title, o_label, o_moving = old or (None, None, None, None)
    parts = []
    if old is None or app != o_app:
        parts.append(f"now: {app}" + (f" — {title}" if title else "") + (f" (was {o_app})" if o_app else ""))
    elif title != o_title:
        parts.append(f"window title: {title or '(none)'}")
    if label and label != o_label:  # 标签没了（换到不贴标签的程序）不单独说
        parts.append(f"looks like (guess): {label}" + (f" (was {o_label})" if o_label else ""))
    if moving != o_moving:
        parts.append(f"moving: {moving}" if moving else "stopped moving")
    return " | ".join(parts)
