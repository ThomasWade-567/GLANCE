"""看懂只变颜色的变化（v1.0，试验，默认关，配置 "color_changes": true 打开）：状态灯由绿变红、血条或人形图长短不变只变颜色。只看像素，不认字，不分软件。

怎么做：每 EVERY_S 秒看一次。每个像素记着「上次停稳时的颜色」，变了又停稳 HOLD 次以后，和原来的颜色比：
名字不一样（绿 → 红，绿 → 浅绿不算）的像素连成一块，就是一处变化。

宁可少报，下面这些都不算：
- 换了内容：周围一圈也跟着变了，或者这一块原来、现在有一次和周围同色（东西出现、消失，不是变色）；
- 鼠标划过、选中一行、勾选框：灰、白、黑和彩色之间互变，只认 SMALL 以内、中间没有洞的一小块（灯亮了、灭了），
  和以前在几种彩色之间变过的地方；
- 选中的标记挪了位置：同时有一处甲变乙、一处乙变甲；
- 原来的颜色没停够 HELD 次（以前报过的地方不限）；同一时刻画面上别处也变了一大片、变完一起停下：镜头动了一下、换镜头、翻页；
- MANY 处以上一起变：换主题、换页面；
- 一直闪：FLASH_S 秒内变过 FLASHES 次的先不说，等它停住 REST_S 秒，颜色和上次说的不一样再说。

看不了的：细线、一行字换了颜色（字和旁边的字一起变）、半透明又压在会动的画面上的、只变深浅的。
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .i18n import tr
from .mask import HIDDEN

EVERY_S = 0.25
STEP = 2  # 每隔这么多像素看一个
SAME = 24  # 相差不到这么多，算没动
CHANGED = 40  # 和原来差这么多，才可能算换了颜色
HOLD = 4  # 连着这么多次没动，算停稳
SETTLED = 6  # 一整块都停稳到这么多次才判断：一块里各处不一定同时停
HELD = 12  # 原来的颜色至少停过这么多次
AT_ONCE = 0.05  # 同时变、同时停的别处占整个画面这么多，就是画面换了
LATER = 4  # 判断不了的再留这么多次：旁边的几块不一定同时停稳，要看得出它们也变了
MIN_SIDE, MIN_AREA = 6, 40  # 比这还小的不看（像素）
MAX_SHARE = 1 / 3  # 长、宽都不能超过画面的这么多
SOLID = 0.35  # 至少占外框的这么多：再少的多半是线条
SMALL = 48
SMALL_SOLID = 0.7
EARLY = 0.1  # 动的背景常有几个像素碰巧连在一起，这么多没停稳不要紧
THIN = 12  # 笔画、线条比这还细的，左右不能有别的也在变：那是一行字换了颜色
LETTERS = 60  # 不到这么高的也一样：可能是字幕里的大字
RING_KEPT = 0.85  # 周围一圈至少这么多没有跟着变
APART = 30  # 和周围至少差这么多
MANY = 4
FLASH_S, FLASHES, REST_S = 20.0, 2, 5.0
KEEP = 100
LABEL_CHARS = 24
KEEP_WORDS = 300

NONE, DARK, GRAY, WHITE, RED, ORANGE, YELLOW, GREEN, CYAN, BLUE, PURPLE, PINK = range(12)
NAMES = ("", "black", "gray", "white", "red", "orange", "yellow", "green", "cyan", "blue", "purple", "pink")
_HUES = ((8, RED), (22, ORANGE), (34, YELLOW), (84, GREEN), (98, CYAN), (129, BLUE), (150, PURPLE), (172, PINK), (256, RED))
_HUE = np.zeros(256, np.uint8)
for _top, _name in reversed(_HUES):
    _HUE[:_top] = _name


def name_of(img: np.ndarray) -> np.ndarray:
    """每个像素叫什么颜色（NAMES 的序号）。img 是 BGR。"""
    h, s, v = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
    out = _HUE[h]
    pale = s < 70
    out[pale] = GRAY
    out[pale & (v > 205)] = WHITE
    out[v < 80] = DARK
    return out


def words(name: str, language=tr) -> str:
    return language({"black": "黑", "gray": "灰", "white": "白", "red": "红", "orange": "橙", "yellow": "黄", "green": "绿",
                     "cyan": "青", "blue": "蓝", "purple": "紫", "pink": "粉"}[name], name)


@dataclass
class Recolor:
    """一处变色。box：截图里的 (左, 上, 右, 下)；start、end：NAMES 里的名字。"""

    box: tuple
    start: str
    end: str


@dataclass
class _Spot:
    box: tuple
    said: str  # 上次说到它时，说它是什么颜色
    now: str
    since: float  # 从什么时刻起是现在的颜色
    times: list = field(default_factory=list)  # 最近变色的时刻
    waiting: bool = False  # 一直在闪，先没说


class Colors:
    """时刻是截到画面的 Unix 时间。"""

    def __init__(self):
        self._shape = None
        self._turn = False
        self._spots: list[_Spot] = []
        self._words: list[tuple[tuple, str]] = []

    def _start(self, s: np.ndarray) -> None:
        self._shape = s.shape
        self._anchor = s.copy()  # 现在这个颜色是从哪一帧开始的
        self._still = np.zeros(s.shape[:2], np.uint8)  # 连着多少次没动
        self._base = s.copy()  # 上次停稳时的颜色
        self._known = np.zeros(s.shape[:2], np.uint8)  # 停稳过没有
        self._held = np.zeros(s.shape[:2], np.uint8)  # 上次停稳时的颜色一共停了多少次
        self._spots = []

    def look(self, img: np.ndarray, ts: float) -> list[Recolor]:
        """看一帧，返回这时该报的。"""
        s = np.ascontiguousarray(img[::STEP, ::STEP])
        if s.shape != self._shape:
            self._start(s)
            return []
        moved = cv2.compare(_apart(s, self._anchor), SAME, cv2.CMP_GT)
        cv2.copyTo(s, moved, self._anchor)
        self._still = cv2.add(self._still, 1)
        self._still[moved > 0] = 0
        steady = cv2.compare(self._still, HOLD, cv2.CMP_GE)
        first = cv2.bitwise_and(steady, cv2.bitwise_not(self._known))
        cv2.copyTo(s, first, self._base)
        self._known = cv2.bitwise_or(self._known, steady)
        other = cv2.compare(_apart(s, self._base), CHANGED, cv2.CMP_GT)
        self._held = cv2.add(self._held, cv2.bitwise_and(cv2.bitwise_not(other), steady) // 255)
        changed = cv2.bitwise_and(other, steady)
        self._turn = not self._turn  # 找形状最费时间，隔一次做一回
        found = self._shapes(s, changed) if self._turn and cv2.countNonZero(changed) else []
        return self._report(found, ts)

    def _shapes(self, s: np.ndarray, changed: np.ndarray) -> list[Recolor]:
        out = []
        x, y, w, h = cv2.boundingRect(changed)
        w, h = max(w, 8), max(h, 8)  # 只有一两个像素宽的，OpenCV 会弄错形状
        x, y = max(min(x, s.shape[1] - w), 0), max(min(y, s.shape[0] - h), 0)
        counts = cv2.calcHist([self._still], [0], None, [256], [0, 256]).ravel()  # 停了这么多次的像素有多少
        area = np.s_[y:y + h, x:x + w]
        still, on = self._still[area], changed[area]
        pairs = cv2.add(cv2.multiply(name_of(self._base[area]), 16), name_of(s[area]))
        pairs = cv2.bitwise_and(pairs, on)
        done = cv2.bitwise_and(cv2.compare(still, SETTLED + LATER, cv2.CMP_GE), on)  # 看过了，以后从现在的颜色比起
        early = cv2.bitwise_and(cv2.compare(still, SETTLED, cv2.CMP_LT), on)
        for pair in np.flatnonzero(cv2.calcHist([pairs], [0], None, [256], [0, 256]).ravel()[1:] * STEP * STEP >= MIN_AREA) + 1:
            a, b = divmod(int(pair), 16)
            if a == b:
                continue
            n, labels, stats, _ = cv2.connectedComponentsWithStats(cv2.compare(pairs, int(pair), cv2.CMP_EQ), connectivity=4)
            good = [i for i in np.flatnonzero(stats[:, 4] * STEP * STEP >= MIN_AREA) if i and self._counts(a, b, x, y, *(int(v) for v in stats[i]))]
            for i in good:
                l, t, bw, bh, _ = (int(v) for v in stats[i])
                box = np.s_[t:t + bh, l:l + bw]
                part = labels[box] == i
                if (early[box][part] > 0).mean() <= EARLY and self._alone(counts, x + l, y + t, part) \
                        and self._recolored(s, changed, x + l, y + t, part):
                    out.append(Recolor(self._box(x + l, y + t, bw, bh), NAMES[a], NAMES[b]))
                    done[box][part] = 255
        cv2.copyTo(s[area], done, self._base[area])
        cv2.copyTo(still, done, self._held[area])
        return out

    @staticmethod
    def _box(x: int, y: int, w: int, h: int) -> tuple:
        return tuple(STEP * v for v in (x, y, x + w, y + h))

    def _counts(self, a: int, b: int, x: int, y: int, l: int, t: int, w: int, h: int, size: int) -> bool:
        """大小、形状像不像一盏灯、一块血条，而不是线条、整页。"""
        if max(a, b) < RED or min(w, h) * STEP < MIN_SIDE:
            return False
        if min(a, b) < RED and max(w, h) * STEP <= SMALL:
            return max(w, h) <= 1.5 * min(w, h) and size >= SMALL_SOLID * w * h
        if min(a, b) < RED and not any(_overlap(p.box, self._box(x + l, y + t, w, h)) >= 0.5 for p in self._spots):
            return False  # 大块的，以前在几种彩色之间变过才信
        return w <= MAX_SHARE * self._shape[1] and h <= MAX_SHARE * self._shape[0] and size >= SOLID * w * h

    def _alone(self, counts: np.ndarray, x: int, y: int, part: np.ndarray) -> bool:
        """原来的颜色停得够久，而且变的时候别处没有一起变。"""
        box = np.s_[y:y + part.shape[0], x:x + part.shape[1]]
        known = any(_overlap(p.box, self._box(x, y, part.shape[1], part.shape[0])) >= 0.5 for p in self._spots)
        if not known and (self._held[box][part] >= HELD).mean() < 0.8:
            return False
        n = int(np.median(self._still[box][part]))
        return n >= 250 or counts[max(n - 1, 0):n + 2].sum() - part.sum() <= AT_ONCE * self._still.size

    def _recolored(self, s: np.ndarray, changed: np.ndarray, x: int, y: int, part: np.ndarray) -> bool:
        """周围一圈没跟着变，而且变色前后都和周围不一样。"""
        thick = 2 * cv2.distanceTransform(np.pad(part, 1).astype(np.uint8), cv2.DIST_L2, 3).max() * STEP
        if thick < THIN or part.shape[0] * STEP < LETTERS:
            reach = part.shape[0]
            beside = changed[y:y + part.shape[0], max(x - reach, 0):x + part.shape[1] + reach]
            if cv2.countNonZero(beside) > 1.5 * part.sum():
                return False
        pad = 4
        t, l = max(y - pad, 0), max(x - pad, 0)
        rows, cols = slice(t, y + part.shape[0] + pad), slice(l, x + part.shape[1] + pad)
        inside = np.zeros(changed[rows, cols].shape, np.uint8)
        inside[y - t:y - t + part.shape[0], x - l:x - l + part.shape[1]] = part
        near, far = cv2.dilate(inside, np.ones((3, 3), np.uint8)), cv2.dilate(inside, np.ones((7, 7), np.uint8))
        ring = (far > 0) & (near == 0)  # 紧挨着的一圈是抗锯齿的边，不看
        body = inside > 0
        if ring.sum() < 8 or (changed[rows, cols][ring] == 0).mean() < RING_KEPT:
            return False
        still = self._still[rows, cols]
        if (np.abs(still[ring].astype(int) - int(np.median(still[body]))) <= 1).mean() > 0.5:  # 周围一起动过、一起停下
            return False
        for img in (self._base[rows, cols], s[rows, cols]):
            colour = np.median(img[body], axis=0)
            if (np.abs(img[ring] - colour).max(axis=1) > APART).mean() < 0.8:
                return False
        return True

    def _report(self, found: list[Recolor], ts: float) -> list[Recolor]:
        swapped = {(r.start, r.end) for r in found}
        found = [r for r in found if (r.end, r.start) not in swapped]
        if len(found) >= MANY:
            found = []
        out = []
        for r in found:
            spot = next((p for p in self._spots if _overlap(p.box, r.box) >= 0.5), None)
            if spot is None:
                self._spots = self._spots[-KEEP:] + [_Spot(r.box, r.start, r.start, ts)]
                spot = self._spots[-1]
            spot.times = [t for t in spot.times if ts - t < FLASH_S] + [ts]
            spot.now, spot.since, spot.box = r.end, ts, r.box
            spot.waiting = len(spot.times) > FLASHES
            if not spot.waiting and r.end != spot.said:
                out.append(Recolor(r.box, spot.said, r.end))
                spot.said = r.end
        for p in self._spots:
            if p.waiting and ts - p.since >= REST_S:
                p.waiting = False
                if p.now != p.said:
                    out.append(Recolor(p.box, p.said, p.now))
                    p.said = p.now
        return out

    # ---- 旁边写着什么 ----

    def read(self, area, lines: list[tuple[tuple, str]]) -> None:
        """area 里刚读过，现在是这些字 [(框, 字)]。坐标和截图一致。"""
        self._words = [w for w in self._words if _overlap(w[0], area) < 0.5][-KEEP_WORDS:] + [
            (box, text) for box, text in lines if len(text) <= LABEL_CHARS and HIDDEN not in text and sum(ch.isalpha() for ch in text) >= 2]

    def label(self, box) -> str:
        """同一排、挨得最近的一行短字；灯多半在字的左边，所以右边的字优先。"""
        best = None
        for b, text in self._words:
            if not (b[1] <= (box[1] + box[3]) / 2 < b[3] or box[1] <= (b[1] + b[3]) / 2 < box[3]):
                continue
            gap = b[0] - box[2] if b[0] >= box[2] - 2 else 2 * (box[0] - b[2]) if b[2] <= box[0] + 2 else None
            if gap is not None and gap <= 3 * (b[3] - b[1]) and (best is None or gap < best[0]):
                best = (gap, text)
        return best[1] if best else ""


def _apart(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """每个像素差多少（三个颜色里差得最多的）。"""
    x, y, z = cv2.split(cv2.absdiff(a, b))
    return cv2.max(cv2.max(x, y), z)


def _overlap(a, b) -> float:
    """叠在一起的部分占较小的那个框多少。"""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    return w * h / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
