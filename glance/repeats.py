"""同一行字只给 AI 一次。

同一行字常常有好几条记录：Windows 自己给的（uia）和从画面上认出来的（text）各一条；先读到半截、后来又读到完整的；
下载百分比每秒一条。日志里照样全留着，查找、等待（wait_for）也照样看得到每一条；只在把记录写成字给 AI 看时，用 once 挑一遍。
原则：去掉的那条，它的内容在留下的里面一定还看得到。拿不准就都留着：
- 要在同一个地方、相隔不到 PAIR_S 秒，中间那里也没有出现过别的字（A 变成 B 又变回 A，三条都留）；
- uia 和 text 是同样的字：留 uia 的（字是准的）。一行 text 可以由好几个控件拼成，每个字都对得上才算；
- 半截和完整的：只去掉在前面的半截。先有完整的、后来变短了，是真的改了，两条都留；
- 差一个字也是不同的字，只有几组 OCR 分不清的（0 和 O、己和已）除外。数字之间不互相当成一样；
- 只有数字在变、而且一直往一个方向走的：列记录时留头尾两条，写明中间还有几个值；说「现在」时只留最新的。

Painted 在另一头，识别线程里用：像素一点没变，却读出了不一样的字，是 OCR 这次认错了，不是字变了，不再报。
"""

import re
import threading
from collections import Counter

import numpy as np

from .figures import _plain, _shape
from .mask import same_row

PAIR_S = 15.0  # 两条记录相隔不到这么多秒，才可能是同一次看到的
RUN = 4  # 同一个地方的数字至少连着这么多条，才只留头尾
MOST = 1000  # 一次最多比这么多条，更早的原样留着
PAD = 6  # 记像素时四周多留几个像素：框每次会差一点
KEEP_S = 60.0  # 和事件层「同一行字 60 秒只报一次」一样
KEEP_LINES = 300
UWP_FRAME = "applicationframehost.exe"

# 每一组里的字，OCR 常常分不清
_ALIKE = str.maketrans({c: group[0] for group in (
    "oO0", "lI1|", "cC", "sS", "vV", "wW", "xX", "zZ", "-–—−", ".。", ",、", "\"“”", "'‘’`", "·•", "己已巳", "未末", "土士", "日曰", "筝箏", "人入")
    for c in group})
_NUMBERS = re.compile(r"\d+(?:[:.,]\d+)*")


def _key(text) -> str:
    return _plain(str(text)).translate(_ALIKE)


def _words(e: dict, chars: int | None) -> list[str]:
    """这条记录里 AI 看得到的字。chars：显示时整条最多留这么多个字。控件前面的「某某程序的按钮：」不算。"""
    whole = " ".join(str(e.get("text") or "").split())
    if e.get("type") != "uia" or not (e.get("name") or e.get("value")):
        return [whole if chars is None else whole[:chars - 1]]
    parts = [" ".join(str(p).split()) for p in (e.get("name"), e.get("value")) if p]
    if chars is None or len(whole) <= chars:
        return parts
    return [whole[at:chars - 1] for p in parts if 0 <= (at := whole.rfind(p)) < chars - 1]


def _app(e: dict) -> str:
    app = str(e.get("app") or "").lower()
    return "" if app == UWP_FRAME else app  # 应用商店的程序刚打开时还查不到真正的名字


def _find(part: tuple[str, str], whole: tuple[str, str]) -> int:
    """part 在 whole 里的位置，找不到是 -1。都是 (换过的, 原来的)。不能把一个数字切开：「20」不在「120」里。"""
    (key, raw), (text, plain) = part, whole
    at = text.find(key)
    while at >= 0:
        end = at + len(key)
        if not (_glued(plain[at - 1:at], raw[0]) or _glued(plain[end:end + 1], raw[-1])):
            return at
        at = text.find(key, at + 1)
    return -1


def _glued(outside: str, inside: str) -> bool:
    return bool(outside) and inside.isdigit() and (outside.isdigit() or outside in ".,:")


class _Item:
    def __init__(self, e: dict, chars: int | None):
        self.e = e
        self.uia = e.get("type") == "uia"
        self.app = _app(e)
        self.ts = float(e.get("ts") or 0)
        x, y, w, h = e["bbox"]
        self.box = (x, y, x + w, y + h)
        words = _words(e, chars)
        self.keys = [(_key(w), _plain(w)) for w in words if _plain(w)]  # (换过分不清的字的, 原来的)
        self.key = " ".join(k for k, _ in self.keys)
        self.raw = " ".join(r for _, r in self.keys)
        self.shape = _shape(" ".join(words))
        self.values = [tuple(int(n) for n in re.findall(r"\d+", m)) for m in _NUMBERS.findall(_plain(" ".join(words)))]
        self.sure = 1.0 if self.uia else float(e.get("confidence") or 0)

    def has(self, o: "_Item") -> bool:
        return any(_find((o.key, o.raw), k) >= 0 for k in self.keys)


def _center_in(a, b) -> bool:
    return b[0] <= (a[0] + a[2]) / 2 < b[2] and b[1] <= (a[1] + a[3]) / 2 < b[3]


def _covered(item: _Item, others: list) -> bool:
    """item 的每个字，都在 others（同一个地方的控件）里。"""
    rest = item.key
    for o in sorted(others, key=lambda o: -len(o.key)):
        if _center_in(item.box, o.box) and o.has(item):
            return True
        if _center_in(o.box, item.box):
            for k in o.keys:
                if (at := _find(k, (rest, item.raw))) >= 0:
                    rest = rest[:at] + "\0" * len(k[0]) + rest[at + len(k[0]):]
    return rest != item.key and not any(ch.isalnum() for ch in rest)


def _piece(p: _Item, w: _Item) -> bool:
    """p 是 w 的一截，而且先看到。"""
    near = (p.box[3] - p.box[1]) / 2
    return (p.ts <= w.ts and len(p.key) < len(w.key) and (w.uia or not p.uia) and w.has(p)
            and p.box[0] >= w.box[0] - near and p.box[1] >= w.box[1] - near and p.box[2] <= w.box[2] + near and p.box[3] <= w.box[3] + near)


def _same_way(items: list) -> bool:
    """每个数字都只往一个方向走。"""
    return all(list(v) in (sorted(v), sorted(v, reverse=True)) for v in zip(*(i.values for i in items)))


def once(events: list[dict], chars: int | None = None, now: bool = False) -> list[dict]:
    """events 按时间排好。返回要给 AI 看的那些，顺序不变；去掉了中间值的那条是拷贝，多一个 between = 去掉几个。

    chars：显示时每条最多留这么多个字，只有留得下的才算看得到。now=True：要的是现在的样子，同一个地方的旧数字不要。"""
    items = [_Item(e, chars) for e in events[-MOST:] if e.get("type") in ("text", "uia") and e.get("bbox")]
    items = [i for i in items if i.key]
    if len(items) < 2:
        return events
    boxes = np.array([i.box for i in items], dtype=np.int32)
    low, high = np.maximum(boxes[:, None, :2], boxes[None, :, :2]), np.minimum(boxes[:, None, 2:], boxes[None, :, 2:])
    shared = (high - low).clip(0).prod(axis=2)  # 两两重叠的面积
    area = np.diag(shared)
    near = [[int(j) for j in np.flatnonzero(row) if j != i and (items[i].app == items[j].app or not items[i].app or not items[j].app)]
            for i, row in enumerate(shared)]

    def between(i: int, j: int) -> bool:
        """i 和 j 之间，那个地方出现过别的字。"""
        a, b = items[i], items[j]
        early, late = min(a.ts, b.ts), max(a.ts, b.ts)
        return any(early < items[k].ts < late and 2 * shared[i, k] > area[i] and k != j
                   and not any(x.has(items[k]) or items[k].has(x) for x in (a, b)) for k in near[i])

    gone = set()
    for i, item in enumerate(items):
        if item.uia and item.e.get("state"):  # 开关的每次变化都留着
            continue
        others = [j for j in near[i] if abs(items[j].ts - item.ts) <= PAIR_S and not between(i, j)]
        if (not item.uia and _covered(item, [items[j] for j in others if items[j].uia])
                or any(_piece(item, items[j]) for j in others)
                or not item.uia and any(not items[j].uia and items[j].key == item.key and same_row(item.box, items[j].box)
                                        and (items[j].sure, -j) > (item.sure, -i) for j in others)):
            gone.add(i)

    middle = Counter()
    for i, item in enumerate(items):  # 只有数字在变的
        if i in gone or not item.values:
            continue
        run = [i]
        for j in near[i]:
            o = items[j]
            if (j > i and j not in gone and o.shape == item.shape
                    and (now or o.uia == item.uia and o.e.get("role") == item.e.get("role"))
                    and 2 * shared[i, j] > min(area[i], area[j]) and same_row(item.box, o.box)):
                if not now and (between(run[-1], j) or not _same_way([items[k] for k in run] + [o])):
                    break
                run.append(j)
        if now:
            gone.update(run[:-1])
        elif len(run) >= RUN:
            gone.update(run[1:-1])
            middle[run[-1]] += len(run) - 2

    left_out = {id(items[i].e) for i in gone}
    counts = {id(items[i].e): n for i, n in middle.items()}
    return [e | {"between": counts[id(e)]} if id(e) in counts else e for e in events if id(e) not in left_out]


class Painted:
    """记着报过的字当时的像素。坐标是截图里的 (左, 上, 右, 下)，时刻是 time.monotonic()。"""

    def __init__(self):
        self._lines: list[tuple] = []  # (文字, 把握, 框, 多留一圈的框, 像素, 时刻)
        self._lock = threading.Lock()

    @staticmethod
    def cut(pixels: np.ndarray, left: int, top: int, box) -> tuple:
        """从一块区域（左上角在 left, top）里裁出这行字，四周多留 PAD。返回给 misread 用的。"""
        h, w = pixels.shape[:2]
        l, t, r, b = max(box[0] - PAD, left), max(box[1] - PAD, top), min(box[2] + PAD, left + w), min(box[3] + PAD, top + h)
        return box, (l, t, r, b), pixels[t - top:b - top, l - left:r - left].copy()

    def misread(self, text: str, sure: float | None, paint: tuple | None, now: float) -> bool:
        """这里报过别的字，像素却一点没变：这次认错了。不是的话就记下这次的。"""
        if paint is None:
            return False
        box, outer, pixels = paint
        with self._lock:
            self._lines = [n for n in self._lines if now - n[5] <= KEEP_S][-KEEP_LINES:]
            for old_text, old_sure, old_box, old_outer, old_pixels, _ in self._lines:
                if (_plain(old_text) != _plain(text) and (sure or 0) <= (old_sure or 0)
                        and max(abs(a - b) for a, b in zip(box, old_box)) <= PAD and _still(box, old_box, outer, old_outer, pixels, old_pixels)):
                    return True
            self._forget(box)
            self._lines.append((text, sure, box, outer, pixels, now))
            return False

    def forget(self, box) -> None:
        """这里又报了字，但没有当时的像素。"""
        with self._lock:
            self._forget(box)

    def _forget(self, box) -> None:
        self._lines = [n for n in self._lines if not same_row(n[2], box)]


def _still(a, b, a_outer, b_outer, a_pixels, b_pixels) -> bool:
    """两次都裁到了的那一片一模一样，而且两行字都整个在里面。"""
    l, t, r, bottom = (max(a_outer[0], b_outer[0]), max(a_outer[1], b_outer[1]), min(a_outer[2], b_outer[2]), min(a_outer[3], b_outer[3]))
    if l > min(a[0], b[0]) or t > min(a[1], b[1]) or r < max(a[2], b[2]) or bottom < max(a[3], b[3]):
        return False

    def part(outer, pixels):
        return pixels[t - outer[1]:bottom - outer[1], l - outer[0]:r - outer[0]]

    return np.array_equal(part(a_outer, a_pixels), part(b_outer, b_pixels))
