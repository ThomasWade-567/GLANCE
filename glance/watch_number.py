"""盯一个数字到没到线（v1.0）：「血量低于 20 告诉我」「到 100% 告诉我」。watch 工具写了 number 时走这里，其余的见 watch.py。

开始时先认准是哪一个数：words 里写的字旁边的那个，或者指定的那一小块里唯一的那个；有好几个就不开始，让 AI 说清楚。
以后每秒看一眼它周围的一小块，画面变了才重新认字，所以比盯整个窗口快。写了 words 的，挪了地方会在整个窗口里再找。

提醒要准，读错一个数就会误报，所以：
- 过了线以后隔 HOLD_S 秒，换一个大小的框重新裁、重新认一次还过线，才算数；同一张图认两次结果总是一样的，换个框才查得出读错；
- 多了或少了几位（120 → 12）多半是读漏了，要再多认一次；数字一样、只丢了小数点或「万」「k」（19.5 → 195）的不信；
- 被别的窗口挡到一点、贴着边被切断、把握不够的不算；那里换成了别的内容的不算；
- 单位换了（900 MB → 1.2 GB）先换算成开始时的单位再比，换算不了的不比。
看不准的时候不提醒，状态里写明原因。
"""

import re
import time
from dataclasses import dataclass, replace

import numpy as np

from .figures import _DATE, _LONG_NUMBER, _TIME
from .mask import HIDDEN, masking
from .state import SURE
from .trend import _NUMBER, _digits, _lost_digits, fmt

OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b, ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}
MARGIN = 3.0  # 平时裁的框：左右各多留这么多个字高
MARGINS = (3.0, 8.0, 5.0)  # 第一次、第二次、第三次认时各留多少
RETRIES = 3  # 过了线又没核对上：画面不再变的话，最多再试这么多次
SHOW = 6
TALL = 360
TRIES = 6  # 开始时最多认这么多帧
START_S = 8.0
AGAIN_S = 0.5
FAR = 25.0  # 同一排右边的数，离说明这么多个字高以内才算它的：再远多半是别的数，它自己的那个这次没认出来
REST = 5.0  # 认字花了 d 秒，至少歇 REST × d 秒，和 watch.py 一样
GAP_S = 1.0  # 只认一小块很快，不用像盯整个窗口那样隔 2 秒
START_MARGINS = (12.0, 6.0)  # 开始时凑近看，左右各多留这么多个字高：说明旁边的数可能还没认出来

_DIGITS = tuple("0123456789,，.")
_LIMIT = re.compile(r"\s*(<=|>=|<|>|≤|≥)\s*([-−]?[\d,]*\.?\d+)\s*[%％]?\s*")
_UNIT = re.compile(r"\s?(?:([a-z]{1,3})(?![a-z])(?!/[^s])|([万亿]))", re.I | re.A)  # MB/s 算 MB，km/h 不算 km
# 能互相换算的单位。没写单位、单位不认识，都是空的
_FAMILIES = [
    {"b": 1, "kb": 1e3, "mb": 1e6, "gb": 1e9, "tb": 1e12},
    {"kib": 1, "mib": 1024, "gib": 1024 ** 2, "tib": 1024 ** 3},
    {"mm": 1, "cm": 10, "m": 1e3, "km": 1e6},
    {"g": 1, "kg": 1e3},
    {"": 1, "k": 1e3, "m": 1e6, "b": 1e9, "万": 1e4, "亿": 1e8},
]
_UNITS = {u for f in _FAMILIES for u in f}


def limit(text: str) -> tuple[str, float]:
    """"< 20" -> ("<", 20.0)"""
    m = _LIMIT.fullmatch(str(text))
    if m is None:
        raise ValueError(f'wrong number {text!r}: write <, <=, > or >= and one number, e.g. "< 20" or ">= 100"')
    return {"≤": "<=", "≥": ">="}.get(m[1], m[1]), float(m[2].replace(",", "").replace("−", "-"))


@dataclass
class Number:
    value: float
    unit: str
    box: tuple  # 这个数大概在哪里：(左, 上, 右, 下)
    row: tuple  # 它那一行，连同旁边说明的那一行
    letters: frozenset  # 它那一行里的字
    sure: bool

    @property
    def shown(self) -> str:
        return fmt(self.value) + self.unit


def _box(ln) -> tuple:
    return ln.left, ln.top, ln.right, ln.bottom


def _level(a, b) -> bool:
    """在同一排（不管左右隔多远）。"""
    ay, by = (a[1] + a[3]) / 2, (b[1] + b[3]) / 2
    return a[1] <= by < a[3] or b[1] <= ay < b[3]


def _union(a, b) -> tuple:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _in_line(ln, labelled: bool) -> list[tuple[int, int, Number]]:
    """一行字里的数：[(从第几个字, 到第几个字, 数)]。45/100 只算前一个；钟点和日期不算。"""
    text = ln.text
    if HIDDEN in text or masking() and not labelled and _LONG_NUMBER.search(_DATE.sub(" ", text)):  # 可能是没写说明的验证码
        return []
    plain = _TIME.sub(lambda m: " " * len(m[0]), _DATE.sub(lambda m: " " * len(m[0]), text))
    wide = [2 if ord(ch) > 0x2e7f else 1 for ch in text]
    per = (ln.right - ln.left) / max(sum(wide), 1)
    out, after = [], None
    for m in _NUMBER.finditer(plain):
        start, digits = m.start(), m[0]
        if after is not None and plain[after:start].strip() in ("/", "／"):  # 「45/100」里的 100
            after = None
            continue
        after = m.end()
        if digits[0] in "-−" and start and not plain[start - 1].isspace() and plain[start - 1] not in "(（:：":  # 「10-20」不是负 20
            digits = digits[1:]
        unit = _UNIT.match(plain, m.end())
        unit = (unit[1] or unit[2]).lower() if unit else ""
        left = ln.left + per * sum(wide[:start])
        box = (round(left), ln.top, round(left + per * sum(wide[start:m.end()])), ln.bottom)
        out.append((start, m.end(), Number(float(re.sub("[,，]", "", digits).replace("−", "-")), unit if unit in _UNITS else "", box, _box(ln),
                                           frozenset(ch.lower() for ch in text if ch.isalpha()),
                                           (ln.score is None or ln.score >= SURE) and plain[m.end():].strip() not in (",", "，"))))  # 「4,」是 4,120 只认出了一截
    return out


def _label(word: str) -> re.Pattern:
    """说明的字。后面可以直接连着数字（OCR 常丢空格：HP45）。"""
    chars = "".join(word.split())
    head = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", chars[0], re.I | re.A) else ""
    tail = r"(?![a-z])" if re.match(r"[a-z]", chars[-1], re.I | re.A) else r"(?!\d)" if chars[-1].isdigit() else ""
    return re.compile(head + r"\s*".join(map(re.escape, chars)) + tail, re.I | re.A)


def find(lines: list, words: list[str]) -> list[Number]:
    """要盯的可能是哪几个数。写了 words：每处说明旁边最近的一个；没写：所有的数。"""
    found = [(ln, [(a, b, replace(n, sure=False) if _torn(n, ln, lines) else n) for a, b, n in _in_line(ln, bool(words))]) for ln in lines]
    if not words:
        return [n for _, ns in found for _, _, n in ns]
    out, labels = [], [_label(w) for w in words]
    for ln, ns in found:
        m = next((m for p in labels if (m := p.search(ln.text))), None)
        if m is None or HIDDEN in ln.text:
            continue
        after = [n for a, _, n in ns if a >= m.end()]
        before = [n for _, b, n in ns if b <= m.start()]
        n = after[0] if after else before[-1] if before else _beside(ln, [(o, os) for o, os in found if o is not ln and os], lines)
        if n is not None and not any(n.box == o.box for o in out):
            out.append(n)
    return out


def _torn(n: Number, line, lines: list) -> bool:
    """一个数被认成了紧挨着的两截（「4」和「,120」）。"""
    h = line.bottom - line.top
    return any(_level(_box(line), _box(o)) and (abs(o.left - n.box[2]) < 0.5 * h and o.text[:1] in _DIGITS or abs(n.box[0] - o.right) < 0.5 * h and o.text[-1:] in _DIGITS)
               for o in lines if o is not line and o.text)


def _beside(label, others: list, lines: list) -> Number | None:
    """说明自己占一行：先找同一排右边的，再找下面、上面、同一排左边的。"""
    b = _box(label)
    h = b[3] - b[1]
    best = None
    for ln, ns in others:
        o = _box(ln)
        tall = max(h, o[3] - o[1])
        if _level(b, o):
            rank = (0, o[0] - b[2]) if o[0] >= b[2] - h / 2 else (3, b[0] - o[2])
            if rank[1] > (3 if rank[0] == 3 else FAR) * tall:
                continue
            lo, hi = min(b[2], o[2]), max(b[0], o[0])
            if any(_level(b, x) and lo <= x[0] and x[2] <= hi for x in map(_box, lines) if x not in (b, o)):  # 中间隔着别的字
                continue
        elif o[0] < b[2] and b[0] < o[2]:
            rank = (1, o[1] - b[3]) if o[1] > b[1] else (2, b[1] - o[3])
            if rank[1] > 1.5 * tall:
                continue
        else:
            continue
        if best is None or rank < best[0]:
            best = (rank, ln, ns[0][2] if rank[0] != 3 else ns[-1][2])
    if best is None:
        return None
    n = best[2]
    return replace(n, row=_union(n.row, b), sure=n.sure and (label.score is None or label.score >= SURE))


def convert(value: float, unit: str, to: str) -> float | None:
    """换算成开始时的单位；换算不了是 None。"""
    if unit == to:
        return value
    family = next((f for f in _FAMILIES if unit in f and to in f), None)
    return None if family is None else value * family[unit] / family[to]


# ---- 盯着 ----

def _around(row, margin: float, window) -> tuple:
    """row（相对窗口）四周多留一点，不超出窗口。"""
    h = row[3] - row[1]
    l, t, r, b = window
    return (max(round(row[0] - margin * h), 0), max(round(row[1] - margin * h / 3), 0),
            min(round(row[2] + margin * h), r - l), min(round(row[3] + margin * h / 3), b - t))


def _usable(n: Number, view, h: int = 2) -> bool:
    """没被挡住、没贴着边被切断（框的边正好是窗口的边时不算）。"""
    l, t, r, b = n.row
    left, top, right, bottom = view.window["rect"]
    ih, iw = view.img.shape[:2]
    if l <= h and view.left > left or t <= 0 and view.top > top or r >= iw - h and view.left + iw < right or b >= ih and view.top + ih < bottom:
        return False
    pad = b - t
    return not any(hl < r + pad and l - pad < hr and ht < b and t < hb for hl, ht, hr, hb in view.holes)


def _shift(box, view, sign: int = 1) -> tuple:
    """图里的框 -> 相对窗口的框（sign=1）；反过来是 -1。"""
    dx, dy = sign * (view.left - view.window["rect"][0]), sign * (view.top - view.window["rect"][1])
    return box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy


def _follow(w, n: Number, view) -> None:
    """记住这个数在哪里，下次只看它周围。离框边还远就不动框：框一动就得重新认。"""
    row = w.row = _shift(n.row, view)
    w.spot = _shift(n.box, view)
    h = row[3] - row[1]
    l, t, r, b = view.window["rect"]
    a = w.area
    if a is None or (row[0] - a[0] < h and a[0] > 0) or (a[2] - row[2] < h and a[2] < r - l) or row[1] <= a[1] and a[1] > 0 \
            or row[3] >= a[3] and a[3] < b - t or a[2] - a[0] > row[2] - row[0] + 4 * MARGIN * h:
        w.area = _around(row, MARGIN, (l, t, r, b))
    old = w.start.get(view.window["id"], view.window)
    w.start = {view.window["id"]: {**view.window, "title": old["title"]}}  # 标题留着开始时的
    w.line = n.letters


def _size(window: dict) -> tuple:
    l, t, r, b = window["rect"]
    return r - l, b - t


def _at(n: Number, view) -> str:
    return f"({view.left + (n.box[0] + n.box[2]) // 2},{view.top + (n.box[1] + n.box[3]) // 2})"


def _cut(view, box):
    """从一张图里再裁一块（box 相对窗口）。"""
    l, t, r, b = _shift(box, view, -1)
    h, w = view.img.shape[:2]
    l, t, r, b = max(l, 0), max(t, 0), min(r, w), min(b, h)
    return replace(view, img=view.img[t:b, l:r], left=view.left + l, top=view.top + t, holes=[(x0 - l, y0 - t, x1 - l, y1 - t) for x0, y0, x1, y1 in view.holes])


def _closer(watcher, w, view, seed, now: float) -> tuple[Number, object] | None:
    """整个窗口的字太小，认得不准：把 seed（相对窗口的框）附近裁出来，换两个大小各认一次，一样才信。"""
    reads = []
    for margin in START_MARGINS:
        cut = _cut(view, _around(seed, margin, view.window["rect"]))
        if min(cut.img.shape[:2]) < 8:
            return None
        _read(watcher, w, cut, now)
        near = _shift(seed, cut, -1)
        found = [n for n in find(w.lines[view.window["id"]], w.words) if _level(n.row, near) and n.row[0] < near[2] and near[0] < n.row[2] and _usable(n, cut)]
        if not found:
            return None
        reads.append((min(found, key=lambda n: abs(n.box[0] + n.box[2] - near[0] - near[2])), cut))
    (a, _), (b, cut) = reads
    return (b, cut) if (a.value, a.unit) == (b.value, b.unit) and (a.sure or b.sure) else None


def _same(a, b) -> bool:
    """两个 (数, 图) 是不是屏幕上同一个地方。"""
    p, q = _shift(a[0].box, a[1]), _shift(b[0].box, b[1])
    return a[1].window["id"] == b[1].window["id"] and _level(p, q) and p[0] < q[2] and q[0] < p[2]


def _seeds(lines: list, words: list[str]) -> list[tuple]:
    """要凑近看的地方：没写 words 是每个数；写了是每处说明，认出了旁边的数就连它一起。"""
    found = find(lines, words)
    if not words:
        return [n.box for n in found]
    rows = [n.row for n in found]
    labels = [_box(ln) for ln in lines if any(_label(x).search(ln.text) for x in words)]
    return rows + [b for b in labels if not any(_level(b, o) and b[0] < o[2] and o[0] < b[2] or b[1] >= o[1] and b[3] <= o[3] and b[0] >= o[0] and b[2] <= o[2] for o in rows)]


def start(watcher, w, views: list, now: float) -> str:
    """认准是哪个数，记进 w。返回不能开始的原因；空 = 可以。
    背景在动时，同一个数这一帧认得出、下一帧认不出：没认准就等下一帧再认，最多 TRIES 次、START_S 秒。"""
    op, line = limit(w.number)
    next_to = " next to " + " / ".join(f'"{x}"' for x in w.words) if w.words else ""
    began, good, seen = time.monotonic(), [], None
    for i in range(TRIES):
        if i:
            if time.monotonic() - began > START_S:
                break
            time.sleep(AGAIN_S)
            again, _ = watcher._views(w)
            if not again or len(again) == len(views) and all(np.array_equal(a.img, v.img) for a, v in zip(again, views)):  # 画面没动，再认也一样
                break
            views = again
        for v in views:
            _read(watcher, w, v, now)
            for seed in _seeds(w.lines[v.window["id"]], w.words)[:SHOW]:
                seen = seen or (seed, v)
                n = _closer(watcher, w, v, _shift(seed, v), now)
                if n is not None and not any(_same(n, o) and n[0].value == o[0].value for o in good):
                    good.append(n)
        if any(_same(a, b) for a in good for b in good if a is not b):  # 同一个地方认出两个不同的数：这一帧不算
            good = []
        if good:
            break
    if not good:
        if seen:
            (l, t, r, b), v = seen
            what = f"the text{next_to[8:]}" if w.words else "a number"
            return (f"there is {what} at ({v.left + (l + r) // 2},{v.top + (t + b) // 2}), but no number close to it can be read reliably (hard to read, "
                    "too far away, covered, or cut off by the edge of the area). Try again, or leave words out and give x and y of the number itself")
        hidden = " A number may be hidden because it looks like a code or card number (privacy mode)." if masking() else ""
        return f"no number found{next_to}. Check with read_screen; clock times don't count.{hidden}"
    if len(good) > 1:
        listed = ", ".join(f"{n.shown} at {_at(n, v)}" for n, v in good)
        return (f"there are {len(good)} numbers{next_to} and it isn't clear which one is meant: {listed}. "
                "Give the center of a smaller area around the right one, or the words next to it")
    n, view = good[0]
    w.window, w.unit, w.last, w.area = view.window["id"], n.unit, n.value, None
    _follow(w, n, view)
    if OPS[op](n.value, line):
        if not w.again:
            return (f"the number is ALREADY {op} {fmt(line)}: it is {n.shown} at {_at(n, view)}. If that is what the user is waiting for, tell them. "
                    "To be told the next time instead (after it has gone back), use again=true")
        w.base = 1
    w.imgs = {}  # 框变小了，下次重新认
    return ""


def started(w) -> str:
    op, line = limit(w.number)
    unit = f"{w.unit}, so the limit means {fmt(line)}{w.unit}" if w.unit else ""
    x, y = _center(w)
    back = "; it is past the limit already, so waiting for it to go back and cross again" if w.base else ""
    return f" The number is {fmt(w.last)}{unit} now, at ({x},{y}): check that this is the right one{back}."


def _center(w) -> tuple:
    l, t, *_ = w.start[w.window]["rect"]
    return l + (w.spot[0] + w.spot[2]) // 2, t + (w.spot[1] + w.spot[3]) // 2


def _read(watcher, w, view, now: float) -> None:
    """OCR 会把矮的图放大到一定的高度，细长的一条放大后反而比整个窗口还慢：先在下面补上空白。"""
    h, width = view.img.shape[:2]
    padded = view.img
    if h < TALL:
        padded = np.empty((TALL, width, *view.img.shape[2:]), view.img.dtype)
        padded[:h], padded[h:] = view.img, np.median(view.img[-1], axis=0).astype(view.img.dtype)
    began = time.perf_counter()
    watcher._read(w, [replace(view, img=padded)], now)
    w.next_read = now + max(GAP_S, (1 + REST) * (time.perf_counter() - began))


def _pick(w, view) -> tuple[Number | None, str]:
    """这次认出来的里面，哪个是一直盯着的那个。"""
    found = find(w.lines[view.window["id"]], w.words)
    spot = w.spot or w.area  # 重启后接着盯的，还不知道在哪：离框中间最近的那个
    spot = _shift(spot, view, -1) if spot else None
    if spot is not None and (len(found) > 1 or not w.words):
        h = spot[3] - spot[1]
        near = [n for n in found if _level(n.box, spot) and n.box[0] < spot[2] + h and spot[0] - h < n.box[2]]
        found = sorted(near, key=lambda n: abs(n.box[0] + n.box[2] - spot[0] - spot[2]))[:1]
    if len(found) != 1:
        return None, "the number can't be found right now"
    n = found[0]
    if not n.sure:
        return None, "the number is read with low confidence"
    if not _usable(n, view):
        return None, "the number is partly covered or cut off"
    if not w.words and w.line is not None and len(w.line) >= 2 and not w.line & n.letters:
        return None, "something else is shown in that place now"
    return n, ""


def _cut_more(watcher, w, view):
    views, _ = watcher._views(replace(w, area=_around(w.row, MARGINS[1], view.window["rect"])))
    return views[0] if views else None


def step(watcher, w, views: list, now: float, first: bool = False) -> None:
    """first：重启后第一次看到它的窗口。"""
    from .watch import HOLD_S, page

    view = views[0]
    wid = view.window["id"]
    op, line = limit(w.number)
    if not w.words and wid in w.start and page(view.window["title"]) != page(w.start[wid]["title"]):
        w.status, w.since = "paused: the window shows another page (title changed)", None
        return
    if w.area and wid in w.start and _size(view.window) != _size(w.start[wid]):  # 窗口变了大小：_views 给的是整个窗口，重新找
        w.area = w.row = w.spot = None
    checking = w.since is not None
    if checking and now - w.since < HOLD_S * w.looks:
        return
    if not checking and (now < w.next_read or wid in w.imgs and np.array_equal(view.img, w.imgs[wid])):
        return
    seen = view.img
    if checking and w.row:  # 换个大小的框再认一次
        area = _around(w.row, MARGINS[1 + (w.looks - 1 + w.retries) % 2], view.window["rect"])
        views, _ = watcher._views(replace(w, area=area))
        if not views:
            return
        view = views[0]
    _read(watcher, w, view, now)
    n, why = _pick(w, view)
    if n is None and not checking and w.row:  # 背景在动时常有一次认不出来：换个大小的框马上再认一次
        again = _cut_more(watcher, w, view)
        if again is not None:
            _read(watcher, w, again, now)
            m, _ = _pick(w, again)
            if m is not None:
                n, why, view = m, "", again
    if n is None and w.words and not checking and w.area:  # 挪了地方：在整个窗口里找
        views, _ = watcher._views(replace(w, area=None))
        if views:
            watcher._read(w, views[:1], now)
            m, _ = _pick(w, views[0])
            if m is not None:
                n, view, w.area = m, views[0], None
    w.imgs = {wid: seen}
    now = watcher.ctx.now()
    value = convert(n.value, n.unit, w.unit) if n is not None else None
    if n is not None:
        if value is None:
            why = f"the unit changed and can't be compared ({n.shown})"
        elif w.last is not None and value != w.last and _digits(n.value) == _digits(w.last) and n.value:
            value, why = None, f"it reads {n.shown}, probably a misread of {fmt(w.last)}{w.unit}"
    if checking and value is None and w.retries < RETRIES:  # 核对时没认出来，不等于变回去了：马上换个框再认
        w.imgs, w.retries = {}, w.retries + 1
        return
    past = value is not None and OPS[op](value, line)
    if value is None or past == bool(w.base):  # 没过线，或者看不准
        if checking and w.retries < RETRIES:  # 刚才过了线、这次没对上：画面不变也再认一次
            w.imgs, w.retries = {}, w.retries + 1
        elif not checking and value is not None:
            w.retries = 0
        w.since, w.looks = None, 0
        w.status = f"watching, but {why}" if why else f"watching, it is {n.shown} now"
        if value is not None:
            w.last = value
            _follow(w, n, view)
        return
    if w.since is None:
        w.since, w.looks, w.first, w.early = now, 1, n.shown, first
        w.needed = 3 if w.last is None or _lost_digits(w.last, n.value) else 2  # 重启后还没有上一个数可比，也多认一次
        w.status = f"it reads {n.shown}, checking again"
        w.imgs = {}  # 核对之前被挡住了的话，露出来还要再认
        _follow(w, n, view)
        return
    w.looks += 1
    if w.looks < w.needed:
        return
    since, before = w.since, w.last
    w.since, w.looks, w.retries, w.last = None, 0, 0, value
    _follow(w, n, view)
    if w.base:  # 回到线这边了，等下一次
        w.base, w.status = 0, f"watching, it is {n.shown} now"
        watcher.save()
        return
    where = " next to " + " / ".join(f'"{x}"' for x in w.words) if w.words else ""
    was = f" (was {fmt(before)}{w.unit})" if before is not None else ""
    text = (f"done: the number{where} in {w.app} is {op} {fmt(line)}{w.unit}: {n.shown}{was}, at {_at(n, view)}, "
            f"first seen {_clock(since)} as {w.first} (ocr, read {w.needed} times)")
    if w.early:
        text += ". It was already past the limit when GLANCE looked again after a restart, so it may have happened earlier"
    old, title = w.start[wid]["title"], view.window["title"]
    if page(old) != page(title):
        text += f'. The window title is now "{title[:80]}" (was "{old[:80]}"): check it is the right page'
    watcher._finish(w, text, now)


def _clock(ts: float) -> str:
    from .watch import _clock

    return _clock(ts)
