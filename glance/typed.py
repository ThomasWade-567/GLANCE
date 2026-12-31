"""一个字一个字打出来的一行：打完停住了，把整行重新读一遍再报。

打字时每次只变了一两个字那么宽的地方，只有那一小块会去识别，读到的是半个词，或者什么都认不出来；
打完以后画面不再变，也就没有人再去读完整的一行。所以这种地方先记下来，停住 QUIET_S 秒后重读一整行（在 pipeline._read_updates 里读）：
- 和这个地方报过的差不多，就不再报；
- 同一个地方 EVERY_S 秒最多重读一次；
- 光标一闪一闪不算变，也不会让它反复重读；光标常在字的右边，所以同一行里先后变过的地方合成一块等；
- 只有数字变了的行归 figures.Updates 管；
- 背景在动（半透明的卡片后面有动画）时，变化区域会把没变的字切成半截：和报过的那行同一个位置、同样的字，不再报（repeats）；
- 一行字删短了（「要删除全部照片吗」变成「要删除」）也报，但要原来有字的地方现在真的空了：OCR 有时只读到半行，那里其实还有字；
- 重读时只带上面几行，说明可能在更远的地方，所以没有说明、又像验证码的不报（完整模式照报）。
"""

import re
import threading
from dataclasses import dataclass
from difflib import SequenceMatcher

import cv2
import numpy as np

from .figures import MOVED, QUIET_S, TOGETHER, _code_like, _plain, _shape
from .mask import code_alone, masking, same_row

EVERY_S = 10.0
CARET = 4  # 变了的地方不宽于这么多像素，是光标在闪
TALLER = 1.25  # 合起来的高度不超过原来的这么多倍，才算同一行
ALIGN = 0.35  # 两行的头或尾相差不超过行高的这么多倍，算对齐
SAME = 0.9  # 和报过的有这么像，就是同一行字（OCR 每次读的会差一点）
MEND = 4  # 报过的那半截至少这么多个字，才看得出是同一行
EDGE = 8  # 左右相邻的像素相差不超过这么多，就是空的地方（渐变的背景也算空）
SLACK = 3  # 按位置估出来的那一截，两边各放宽几个字
KEEP_LINES = 500
KEEP_WAITING = 20
KEEP_DONE = 50

_CODE = re.compile(r"(?<![A-Za-z0-9])(?=[A-Z]*\d)(?=\d*[A-Z])[A-Z0-9]{5,8}(?![A-Za-z0-9])")  # A7K9Q2


@dataclass
class _Place:
    box: tuple
    since: float  # 最近一次变化截到的 Unix 时间
    pixels: np.ndarray | None = None
    still: float = 0.0  # 从什么时刻起没再变
    moved: bool = False  # 上次 wait 以后真的变过（不只是光标在闪）


def _joined(a, b):
    """同一行里先后变过的两块合成一块；合起来高了很多，是上下两行，返回 None。"""
    if not same_row(a, b):
        return None
    top, bottom = min(a[1], b[1]), max(a[3], b[3])
    tall = max(a[3] - a[1], b[3] - b[1])
    return (min(a[0], b[0]), top, max(a[2], b[2]), bottom) if bottom - top <= TALLER * tall else None


def _unchanged(a: np.ndarray, b: np.ndarray) -> bool:
    if a.shape != b.shape:
        return False
    if not a.size:
        return True
    columns = np.flatnonzero((cv2.absdiff(a, b) > MOVED).any(axis=(0, 2)))
    return not len(columns) or columns[-1] - columns[0] < CARET


def _inside(a, b) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and a[2] <= b[2] and a[3] <= b[3]


def _longer(old: str, new: str) -> bool:
    """old 是 new 的一截：以前只报了半句（「天先写到这里」），哪怕只差一个字也要再报。只差标点不算；行尾的光标常被读成 l、I、1，也不算。"""
    at = new.find(old) if old else -1
    return at >= 0 and any(c.isalnum() for c in new[:at] + new[at + len(old):].strip("lI1i"))


def _empty(pixels: np.ndarray, old, new) -> bool:
    """old 那一片（pixels）里，除了 new 这行字和它旁边的光标，什么都没有。"""
    if pixels.shape[1] < 2:
        return False
    edges = (cv2.absdiff(pixels[:, 1:], pixels[:, :-1]) > EDGE).any(axis=2)
    near = (new[3] - new[1]) // 3
    l, t, r, b = (max(v, 0) for v in (new[0] - near - old[0], new[1] - near - old[1], new[2] + near - old[0], new[3] + near - old[1]))
    edges[t:b, l:r] = False
    return not edges.any()


def _size(ch: str) -> int:
    return 2 if ord(ch) > 0x2E7F else 1  # 汉字的宽度大约是字母的两倍


def _part(text: str, box, left: float, right: float) -> str:
    """一行字里，大约在 left~right 之间的那一截。"""
    total, at, out = sum(map(_size, text)), 0, []
    for i, ch in enumerate(text):
        x = box[0] + (at + _size(ch) / 2) / total * (box[2] - box[0])
        at += _size(ch)
        if left <= x <= right:
            out.append(i)
    return text[max(out[0] - SLACK, 0):out[-1] + 1 + SLACK] if out else ""


def _center_in(a, b) -> bool:
    return b[0] <= (a[0] + a[2]) / 2 < b[2] and b[1] <= (a[1] + a[3]) / 2 < b[3]


def _errors(text: str, rows: list[str]) -> int:
    """text 是不是 rows 里各取一截、按顺序接起来的：最少差几个字。"""
    cost = list(range(len(text) + 1))
    for row in rows:
        last, best = cost, cost
        for ch in row:
            now = [cost[0]]
            for i, a in enumerate(text, 1):
                now.append(min(cost[i], last[i] + 1, now[i - 1] + 1, last[i - 1] + (a != ch)))
            last, best = now, [min(a, b) for a, b in zip(best, now)]
        cost = best
    return cost[-1]


class Typed:
    """坐标都是虚拟桌面坐标 (左, 上, 右, 下)，时刻是 time.monotonic()。"""

    def __init__(self):
        self._lines: list[tuple[str, tuple]] = []  # 报过的字
        self._waiting: list[_Place] = []
        self._done: list[tuple[tuple, np.ndarray, float]] = []  # 重读过的地方、当时的像素、时刻
        self._lock = threading.Lock()

    def remember(self, text: str, box) -> None:
        """报过这行字了。中心落在它里面的旧字被它换掉。"""
        def covered(b):
            return same_row(b, box) and box[0] <= (b[0] + b[2]) / 2 < box[2]

        with self._lock:
            self._lines = [n for n in self._lines if not covered(n[1])][-KEEP_LINES:] + [(text, box)]

    def repeats(self, text: str, box, cut: tuple[bool, bool]) -> bool:
        """被变化区域切断的半行：那里报过整行，看得见的这一截又和报过的一样，就是背景在动，字没变。

        没切断的那一头要和报过的那行对齐：长出来了是接着打了字，短了是删了字，都不算。含数字的一个字都不能差。"""
        if not any(cut):
            return False
        new, tall = _plain(text).lower(), box[3] - box[1]
        with self._lock:
            old = [(_plain(t).lower(), b) for t, b in self._lines
                   if min(b[2], box[2]) > max(b[0], box[0]) and min(b[3], box[3]) - max(b[1], box[1]) >= 0.5 * min(b[3] - b[1], tall)]
        if not new or not old:
            return False
        left, right = min(b[0] for _, b in old), max(b[2] for _, b in old)
        if box[0] < left - ALIGN * tall or box[2] > right + ALIGN * tall:  # 伸到报过的字外面去了
            return False
        if not cut[0] and box[0] > left + ALIGN * tall or not cut[1] and box[2] < right - ALIGN * tall:
            return False
        old.sort(key=lambda o: o[1][1])
        rows = [t for t, _ in old]
        if len(old) == 1 and old[0][1][3] - old[0][1][1] <= TALLER * tall:  # 都只有一行：只和同一个位置的那一截比
            rows = [_part(*old[0], box[0], box[2])]
        inner = new[cut[0]:len(new) - cut[1]]  # 切口上的那个字只剩一半，常认错；里面的一个字都不能差：「a - b」改成「a * b」也是改
        fits = not _errors(new, rows) or len(inner) > 1 and not any(c.isdigit() for c in new) and not _errors(inner, rows)
        if not fits:
            if _errors(inner, rows) > len(inner) / 2:  # 整个换了字：忘掉原来那行，以后换回来也要报
                with self._lock:
                    self._lines = [n for n in self._lines if not any(n[1] is b for _, b in old)]
            return False

        def undone(t, b) -> bool:
            """b 是一行里后来改过的一截，现在的字和它对不上：又改回来了。"""
            around = [o for o, place in old if place is not b and _center_in(b, place)]
            seen = min(b[2], box[2]) - max(b[0], box[0]) > (b[2] - b[0]) / 2
            return bool(around) and seen and _errors(t, around) > 0 and t not in new and inner not in t

        return not any(undone(t, b) for t, b in old)

    def wait(self, box, since: float) -> None:
        """这一小块变了，没读到完整的字。"""
        with self._lock:
            place = _Place(box, since)
            for p in list(self._waiting):
                both = _joined(p.box, place.box)
                if both is None:
                    continue
                self._waiting.remove(p)
                if both == p.box:  # 没有变大：接着等，光标在闪不重新计时
                    p.since, p.moved = since if p.moved else p.since, False
                    place = p
                else:
                    place = _Place(both, since)
            self._waiting = self._waiting[-KEEP_WAITING:] + [place]

    def due(self, now: float, grab, window, take: bool = True, beside=None) -> list:
        """取出停住了的，用法和 figures.Updates.due 一样。beside：反正要重读这个框附近，只取它旁边的。"""
        with self._lock:
            ready, still = [], []
            for p in list(self._waiting):
                pixels = grab(p.box)
                if p.pixels is None or not _unchanged(p.pixels, pixels):
                    p.pixels, p.still, p.moved = pixels.copy(), now, True
                elif now - p.still >= QUIET_S:
                    if any(_inside(p.box, box) and _unchanged(old[p.box[1] - box[1]:p.box[3] - box[1], p.box[0] - box[0]:p.box[2] - box[0]], pixels)
                           for box, old, _ in self._done):
                        self._waiting.remove(p)  # 读过了，之后只有光标在闪
                        continue
                    still.append(p)
                    if all(now - t >= EVERY_S for box, _, t in self._done if same_row(box, p.box)):
                        ready.append(p)
            if not take or not ready and beside is None:
                return []
            near = beside or ready[0].box
            # 旁边也停住了的一起读，不用等满 EVERY_S：反正要读这一片
            ready = [p for p in still if p.box == near or abs(p.box[1] - near[1]) <= TOGETHER and window(p.box) == window(near)]
            self._waiting = [p for p in self._waiting if not any(p is q for q in ready)]
            self._done = ([d for d in self._done if not any(same_row(d[0], p.box) for p in ready)]
                          + [(p.box, grab(p.box).copy(), now) for p in ready])[-KEEP_DONE:]
            return ready

    def mends(self, text: str, box) -> bool:
        """这一行以前只报过半截（被拆成几段，或者没打完），这次顺带读到了完整的。"""
        new = _plain(text)
        with self._lock:
            old = [_plain(t) for t, b in self._lines if same_row(b, box)]
        return any(len(o) >= MEND and _longer(o, new) for o in old)

    def changed(self, text: str, box, words: bool, now: float, grab=None) -> bool:
        """重读到的完整一行要不要报。grab(框) = 那里现在的像素；不给就看不出是不是删短了。"""
        if not words or masking() and (code_alone(text) or _CODE.search(text) or _code_like(text, "")):
            return False
        new = _plain(text)
        with self._lock:
            if grab is not None:  # 删短了：原来的长句不在了，忘掉它，以后再写回来也要报
                self._lines = [n for n in self._lines if not (same_row(n[1], box) and _longer(new, _plain(n[0])) and _empty(grab(n[1]), n[1], box))]
            old = [_plain(t) for t, b in self._lines if same_row(b, box)]
        return not any(new in o or _shape(new) == _shape(o) or not _longer(o, new) and SequenceMatcher(None, o, new, False).ratio() >= SAME for o in old)
