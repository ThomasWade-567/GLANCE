"""长期盯着（v0.6.5）：AI 交代一件事（「这一块出现『下载完成』就告诉我」），Glance 一直看着，等到了提醒一次就结束。

给 builtin:mcp 的 watch、watches 工具用。只做两种能说准的：某段字出现了，或者不见了。宁可少报也不误报：
- 只看指定的窗口（或窗口里的一块），窗口挪动时跟着走；上面盖着的窗口先涂黑，别的窗口里的字不算；
- 出现：OCR 把握够高、字完全对上，而且隔 HOLD_S 秒再看还在；「未完成」不算「完成」，incomplete 不算 complete；
- 不见：窗口没被挡、没换页、没变小，两次都读不到，那个地方的画面也确实变了；
- 看不成的时候（最小化、被挡住）先停着，状态里写明原因；窗口关了、指定的那块因为窗口变了大小找不到了，就如实说并结束。

画面没变就不重新认字；认一次字花了 d 秒，至少歇 REST × d 秒，所以盯整个大窗口也不会一直占着 CPU。
提醒里只写要找的字、位置、窗口标题和 AI 自己写的目标，不带屏幕上别的字（可能藏着给 AI 的指令）。只记在内存里。
"""

import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime

import numpy as np

from .mask import mask
from .state import SURE

TICK_S = 1.0  # 每隔这么多秒看一下画面变没变
HOLD_S = 1.5  # 隔这么久再看还是这样才算
READ_GAP_S = 2.0  # 同一件事两次认字最少隔这么多秒
REST = 5.0
LOST_S = 20.0  # 窗口没了、大小变了，过这么久还没恢复就结束
MINUTES = 120.0
MINUTES_MAX = 24 * 60.0
MAX_ACTIVE = 5  # 最多同时盯这么多件
KEEP_DONE = 20  # 结束了的最多留这么多件给 watches 看
MAX_WINDOWS = 3  # 只写了软件时，最多看它最上面的这么多个窗口
MIN_SIDE = 16
OVERLAY = 0.9  # 半透明的窗口盖住这么多：是整屏的浮层，不当成挡住


def pattern(word: str) -> re.Pattern:
    """要找的字：不分大小写，空格可有可无；前后不能还连着字母数字，前面不能是「未」「不」「not」这类。"""
    chars = "".join(word.split())
    ascii_word = re.compile(r"[a-z0-9]", re.I | re.A)
    head = r"(?<![a-z0-9])(?<!not )" if ascii_word.match(chars[0]) else ""
    tail = r"(?![a-z0-9])" if ascii_word.match(chars[-1]) else ""
    return re.compile(r"(?<![未不没沒无無])" + head + r"\s*".join(map(re.escape, chars)) + tail, re.I | re.A)


def nearly(word: str, text: str) -> bool:
    """差一个字以内也算（OCR 认错一个字）。只用来防止误报「不见了」。"""
    a, b = "".join(word.split()).lower(), "".join(text.split()).lower()
    allowed = 1 if len(a) >= 4 else 0
    return any(sum(x != y for x, y in zip(a, b[i:i + len(a)])) <= allowed for i in range(len(b) - len(a) + 1))


def page(title: str) -> str:
    """标题去掉数字和符号：「45% - 下载」和「46% - 下载」是同一页。"""
    return re.sub(r"[\W\d_]+", "", title).lower()


def _clock(ts: float) -> str:
    return f"{datetime.fromtimestamp(ts):%H:%M:%S}"


def _overlap(a, b):
    l, t, r, b_ = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (l, t, r, b_) if l < r and t < b_ else None


@dataclass
class View:
    """一个窗口（或它的一块）现在的样子。"""

    window: dict
    img: np.ndarray
    left: int
    top: int
    covered: bool  # 有一部分被别的窗口挡着


@dataclass
class Match:
    window: int
    x: int
    y: int
    sure: bool
    box: tuple  # 在 img 里的 (左, 上, 右, 下)
    pixels: np.ndarray
    word: str  # 对上的是哪个词；「不见」时差一个字的也算，这时是空的


@dataclass
class Watch:
    id: int
    goal: str
    words: list[str]
    gone: bool
    again: bool
    app: str
    title: str  # 只在窗口标题包含这个时看
    area: tuple | None  # 相对窗口左上角的 (左, 上, 右, 下)；None = 整个窗口
    window: int | None  # 指定了一块时：哪个窗口
    client: str
    created: float
    expires: float
    start: dict[int, dict] = field(default_factory=dict)  # 开始时的窗口：编号 -> 窗口
    base: int = 0  # 「再出现一次」：已经有几处
    status: str = "watching"
    result: str = ""  # 结束时的一句话；空 = 还在盯
    done_at: float = 0.0
    seen: list[Match] = field(default_factory=list)  # 「不见了」：最后一次看到的地方
    imgs: dict[int, np.ndarray] = field(default_factory=dict)  # 上次认字时的画面
    lines: dict[int, list] = field(default_factory=dict)
    next_read: float = 0.0
    since: float | None = None  # 从什么时候起条件成立
    fewer: float | None = None  # 从什么时候起比 base 少
    lost: float | None = None  # 从什么时候起窗口没了或变了大小

    def what(self) -> str:
        words = " / ".join(f'"{w}"' for w in self.words)
        where = ("an area of " if self.area else "") + self.app
        return f"{words} {'disappears from' if self.gone else 'appears in'} {where}"


class Watcher:
    """ctx：插件的 ctx（要有 now、grab、windows）；read(图) 返回遮挡过的 layout.Line；done(watch) 在一件事结束时调用。"""

    def __init__(self, ctx, read, done):
        self.ctx, self.read, self.done = ctx, read, done
        self.items: list[Watch] = []
        self._next_id = 1
        self._lock = threading.RLock()

    # ---- 给工具用 ----

    def active(self, client: str | None = None) -> list[Watch]:
        with self._lock:
            return [w for w in self.items if not w.result and client in (None, w.client)]

    def find(self, wid: int) -> Watch | None:
        with self._lock:
            return next((w for w in self.items if w.id == wid), None)

    def add(self, args: dict, client: str = "") -> tuple[Watch | None, str]:
        """开始盯一件事。返回 (Watch, 说明)；没有开始时是 (None, 原因)。"""
        words = args.get("words")
        words = [words] if isinstance(words, str) else words or []
        words = [str(w).strip() for w in words if str(w).strip()]
        if not words:
            raise ValueError("watch needs words: the text to wait for")
        app, x, y = str(args.get("app") or "").lower(), args.get("x"), args.get("y")
        if (x is None) != (y is None):
            raise ValueError("watch needs both x and y, or neither")
        if x is None and not app:
            raise ValueError("watch needs x and y (the center of an area) or app (e.g. chrome.exe)")
        if len(self.active()) >= MAX_ACTIVE:
            return None, f"not started: already watching {MAX_ACTIVE} things; cancel one with watches first"
        now = self.ctx.now()
        minutes = min(max(float(args.get("minutes") or MINUTES), 1.0), MINUTES_MAX)
        w = Watch(0, " ".join(str(args.get("goal") or "").split())[:200], words, bool(args.get("gone")), bool(args.get("again")), app,
                  str(args.get("title") or "").strip().lower(), None, None, client, now, now + minutes * 60)
        if x is not None:
            why = self._bind(w, float(x), float(y), float(args.get("width") or 480), float(args.get("height") or 360))
            if why:
                return None, "not started: " + why
        views, why = self._views(w)
        if not views:
            return None, "not started: " + why
        self._read(w, views, now)
        found = self._matches(w, views)
        w.start = {v.window["id"]: v.window for v in views}
        at = ", ".join(f"({m.x},{m.y})" for m in found[:5])
        if w.gone:
            if not found:
                return None, "not started: the text is not there now, so it can't disappear. Check the spelling with read_screen"
            w.seen = found
        elif found and not w.again:
            return None, (f"not started: the text is ALREADY there now, at {at}. If that is what the user is waiting for, tell them. To wait for a "
                          "new one, use more specific words or a smaller area, or again=true (one more appears, or this one goes and comes back)")
        else:
            w.base = len(found)
        with self._lock:
            w.id, self._next_id = self._next_id, self._next_id + 1
            self.items.append(w)
            finished = [i for i in self.items if i.result]
            for old in finished[:-KEEP_DONE]:
                self.items.remove(old)
        note = f"; it is there {w.base} time(s) already, so waiting for another one" if w.base else ""
        return w, (f"watch {w.id} started: until {w.what()}{note}. Gives up at {_clock(w.expires)}. The window must stay visible: while it is "
                   "minimized or covered GLANCE can't see it and waits. Tell the user that.")

    def cancel(self, wid: int) -> str:
        with self._lock:
            w = self.find(wid)
            if w is None or w.result:
                return f"no active watch {wid}"
            w.result, w.done_at = f"watch {wid} cancelled", self.ctx.now()
            self._free(w)
        return w.result

    def describe(self) -> str:
        now, out = self.ctx.now(), []
        with self._lock:
            for w in self.items:
                goal = f" | goal: {w.goal}" if w.goal else ""
                if w.result:
                    out.append(f"[{_clock(w.done_at)}] {w.result}")
                else:
                    out.append(f"watch {w.id}: waiting until {w.what()}, for {int((now - w.created) / 60)} min, gives up at "
                               f"{_clock(w.expires)} | {w.status}{goal}")
        return mask("\n".join(out)) if out else "no watches (they are forgotten when GLANCE closes)"

    # ---- 一直看着 ----

    def tick(self) -> None:
        for w in self.active():
            self._step(w, self.ctx.now())

    def _step(self, w: Watch, now: float) -> None:
        if now >= w.expires:
            return self._finish(w, f"gave up: not seen in {int((w.expires - w.created) / 60)} min (last status: {w.status})", now)
        views, why = self._views(w)
        if not views:
            w.status, w.since, w.fewer = f"paused: {why}", None, None
            if why.startswith("lost"):
                w.lost = now if w.lost is None else w.lost
                if now - w.lost >= LOST_S:
                    self._finish(w, f"stopped, NOT seen: {why[6:]}. Set a new watch if it is still needed", now)
            else:
                w.lost = None
            return
        w.lost = None
        ids = {v.window["id"] for v in views}
        same = ids == set(w.imgs) and all(np.array_equal(v.img, w.imgs[v.window["id"]]) for v in views)
        if not same:
            if now < w.next_read and not (w.since is not None and now - w.since >= HOLD_S):  # 正等着确认的不用再歇
                return
            self._read(w, views, now)
            now = self.ctx.now()  # 认字可能花了几秒
        found = self._matches(w, views)
        full = self._full(w, views)
        w.status = "watching" if full is None else f"watching, {full}"
        if w.gone:
            hit = full is None and not found and not self._still_there(w, views)
            if found:
                w.seen = found
        else:
            sure = [m for m in found if m.sure]
            hit = len(sure) > w.base
            if found and not sure:
                w.status += "; maybe there, but read with low confidence"
            if len(found) < w.base and full is None:  # 原来的不见了：稳住了才少算，下次再出现就算新的
                w.fewer = now if w.fewer is None else w.fewer
                if now - w.fewer >= HOLD_S:
                    w.base, w.fewer = len(found), None
            else:
                w.fewer = None
        if not hit:
            w.since = None
        elif w.since is None:
            w.since = now
        elif now - w.since >= HOLD_S:
            self._finish(w, self._happened(w, views, found), now)

    def _happened(self, w: Watch, views: list[View], found: list[Match]) -> str:
        if w.gone:
            words = " / ".join(f'"{x}"' for x in w.words)
            m = w.seen[-1]
            return (f"ended: {words} is no longer visible in {w.app}, was at ({m.x},{m.y}), gone since {_clock(w.since)}. "
                    "This does NOT say it went well: it may have finished, failed, been cancelled or scrolled away. Look before telling the user")
        m = [m for m in found if m.sure][-1]
        text = f'done: "{m.word}" appeared in {w.app} at ({m.x},{m.y}), first seen {_clock(w.since)} (ocr, read twice)'
        title = next(v.window["title"] for v in views if v.window["id"] == m.window)
        old = w.start.get(m.window)
        if old is None or page(old["title"]) != page(title):
            text += f'. The window title is now "{title[:80]}"' + (f' (was "{old["title"][:80]}")' if old else "") + ": check it is the right page"
        return text

    def _finish(self, w: Watch, text: str, now: float) -> None:
        with self._lock:
            if w.result:  # 刚被取消
                return
            w.result = mask(f"watch {w.id} {text}" + (f" | goal: {w.goal}" if w.goal else ""))
            w.done_at = now
            self._free(w)
        self.done(w)

    @staticmethod
    def _free(w: Watch) -> None:
        w.imgs, w.lines, w.seen = {}, {}, []

    # ---- 看画面 ----

    def _bind(self, w: Watch, x: float, y: float, width: float, height: float) -> str:
        """指定了一块：找到那里的窗口，记下相对位置。返回不行的原因。"""
        top = next((n for n in self.ctx.windows() if not n["minimized"] and _overlap(n["rect"], (x, y, x + 1, y + 1))), None)
        if top is None:
            return "no window there"
        if not top["seen"]:
            return "the window there is hidden from GLANCE by the user"
        if w.app and top["app"] != w.app:
            return f"the window there belongs to {top['app']}, not {w.app}"
        rect = top["rect"]
        area = _overlap(rect, tuple(round(v) for v in (x - width / 2, y - height / 2, x + width / 2, y + height / 2)))
        if area is None or area[2] - area[0] < MIN_SIDE or area[3] - area[1] < MIN_SIDE:
            return "the area is too small"
        w.app, w.window = top["app"], top["id"]
        w.area = (area[0] - rect[0], area[1] - rect[1], area[2] - rect[0], area[3] - rect[1])
        w.start = {top["id"]: top}
        return ""

    def _views(self, w: Watch) -> tuple[list[View], str]:
        """现在看得见的部分，或者 ([], 原因)。原因以 lost 开头 = 多半回不来了。"""
        windows = self.ctx.windows()
        if not windows:
            return [], "no frame yet"
        mine = [(i, n) for i, n in enumerate(windows) if n["seen"] and n["app"] == w.app and w.window in (None, n["id"])]
        if not mine:
            return [], f"lost: the window of {w.app} was closed or hidden"
        open_ = [(i, n) for i, n in mine if not n["minimized"]]
        if not open_:
            return [], f"{w.app} is minimized"
        if w.title:
            open_ = [(i, n) for i, n in open_ if w.title in n["title"].lower()]
            if not open_:
                return [], f"no window of {w.app} has the title asked for"
        if w.area and (old := w.start.get(w.window)):
            (l, t, r, b), (ol, ot, or_, ob) = open_[0][1]["rect"], old["rect"]
            if (r - l, b - t) != (or_ - ol, ob - ot):
                return [], "lost: the window changed size, so the area is no longer in the same place"
        views, why = [], "the window is outside the screens"
        for i, n in open_[:MAX_WINDOWS]:
            l, t, r, b = n["rect"]
            rect = (l + w.area[0], t + w.area[1], l + w.area[2], t + w.area[3]) if w.area else (l, t, r, b)
            img = self.ctx.grab(bbox=[rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]])
            if img is None or min(img.shape[:2]) < MIN_SIDE:
                continue
            if img.shape[:2] != (rect[3] - rect[1], rect[2] - rect[0]):  # 伸出屏幕的部分被切掉了：不知道切在哪边，坐标会错
                why = "the window is partly outside the screens"
                continue
            covered, blocked = False, False
            for up in windows[:i]:
                part = None if up["minimized"] else _overlap(up["rect"], rect)
                if part is None:
                    continue
                share = (part[2] - part[0]) * (part[3] - part[1]) / (img.shape[0] * img.shape[1])
                if up["layered"] and share >= OVERLAY:
                    continue
                covered, blocked = True, blocked or share >= OVERLAY
                img[part[1] - rect[1]:part[3] - rect[1], part[0] - rect[0]:part[2] - rect[0]] = 0
            if blocked:
                why = f"{w.app} is covered by another window"
                continue
            views.append(View(n, img, rect[0], rect[1], covered))
        return views, why

    def _read(self, w: Watch, views: list[View], now: float) -> None:
        started = time.perf_counter()
        w.lines = {v.window["id"]: self.read(v.img) for v in views}
        w.imgs = {v.window["id"]: v.img for v in views}
        w.next_read = now + max(READ_GAP_S, (1 + REST) * (time.perf_counter() - started))

    def _matches(self, w: Watch, views: list[View]) -> list[Match]:
        """要找的字现在在哪几处。等「不见」时放宽：差一个字也算还在。"""
        wanted, out = [(x, pattern(x)) for x in w.words], []
        for v in views:
            for ln in w.lines[v.window["id"]]:
                word = next((x for x, p in wanted if p.search(ln.text)), "")
                if word or w.gone and any(nearly(x, ln.text) for x in w.words):
                    box = (max(ln.left, 0), max(ln.top, 0), ln.right, ln.bottom)
                    out.append(Match(v.window["id"], v.left + (ln.left + ln.right) // 2, v.top + (ln.top + ln.bottom) // 2,
                                     ln.score is None or ln.score >= SURE, box, v.img[box[1]:box[3], box[0]:box[2]].copy(), word))
        return out

    def _full(self, w: Watch, views: list[View]) -> str | None:
        """和开始时一样看得全：None；否则是原因。看不全时，读不到不等于没有。"""
        now = {v.window["id"]: v for v in views}
        for wid, old in w.start.items():
            v = now.get(wid)
            if v is None:
                return "but one of its windows can't be seen"
            if v.covered:
                return "partly covered by another window"
            if page(v.window["title"]) != page(old["title"]):
                return "but the window shows another page (title changed)"
            (l, t, r, b), (ol, ot, or_, ob) = v.window["rect"], old["rect"]
            if r - l < or_ - ol or b - t < ob - ot:
                return "but the window is smaller than at the start"
        return None

    def _still_there(self, w: Watch, views: list[View]) -> bool:
        """OCR 这次没读到，但那个地方的画面没变：还在。"""
        now = {v.window["id"]: v.img for v in views}
        for m in w.seen:
            l, t, r, b = m.box
            part = now[m.window][t:b, l:r] if m.window in now else None
            if part is not None and part.shape == m.pixels.shape and part.size \
                    and (np.abs(part.astype(np.int16) - m.pixels) > 16).mean() < 0.005:
                return True
        return False
