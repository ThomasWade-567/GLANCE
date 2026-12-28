"""看懂横着的进度条、血条在变长还是变短（v0.7）：只看像素，不认字，不分软件。判断升降的规则和数字一样，见 trend.Series。

怎么做：
- 每 FIND_S 秒找一次「像进度条」的长条：横着、一种颜色（可以渐变）、高 6～48 像素、长是高的 3 倍以上。按钮、输入框也会被找到，
  但它们不会一点一点变长变短，所以不会报；
- 找到的每 EVERY_S 秒量一次：从固定的左边往右，填到哪里。左边挪了、整条没了（换了画面）就不再盯。

宁可少报：
- 要连着变才报；只跳了一下的，以前也动过才报；
- 填的部分缩短时，上下的画面也在同一个地方断开，是别的窗口盖上来了，不报；好几条同时变也不报（多半是滚动或盖住）；
- 总长：空的那一段看得出到哪里就用它，看不出就用见过的最长的（所以看不出总长、又一直在变长的不报）。

看不了的：竖着的、圆形的、从右往左填的、比 6 像素还细的、条上写着字的（字会把颜色切断，但那样的数字 trend.py 会读）。
"""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .trend import TOGETHER_S, Move, Series

EVERY_S = 0.25
FIND_S = 1.0
SURE_S = 3.0  # 一直都在，过了这么久才信：路边的牌子一闪而过，也像一条
STEP = 2  # 找的时候每隔这么多像素看一个
MIN_W, MIN_H, MAX_H = 60, 6, 48
RATIO = 3
EDGE = 14  # 相邻两列差这么多，算到了边
COLOR = 40  # 颜色差这么多，算换了颜色
OUTSIDE = 20  # 和外面的颜色至少差这么多
KEEP = 60  # 最多盯这么多条
MANY = 3  # 这么多条同时变：不是进度条
SMALLEST = 2.0  # 变了不到总长的这么多（%），不算变


@dataclass(eq=False)
class Bar:
    box: tuple  # 截图里的 (左, 上, 右, 下)，右 = 见过的最长（或空的那一段的尽头）
    color: np.ndarray  # 最左边的颜色
    fill: int  # 现在填了多少像素
    around: tuple  # 填到头的地方上面、下面的画面
    known: bool = False  # 总长是看出来的，不是猜的
    series: Series = field(default_factory=lambda: Series(exact=False))
    changed: float = -1e9
    hid: int = 0
    born: float = 0.0


def _edges(rows: np.ndarray) -> np.ndarray:
    """rows：几行像素。返回每两列之间是不是边（多数行都是才算）。"""
    d = cv2.absdiff(rows[:, 1:], rows[:, :-1]).max(axis=2) > EDGE
    return d.mean(axis=0) > 0.5


def find(img: np.ndarray) -> list[tuple[int, int, int, int]]:
    """整张图里像进度条的长条 [(左, 上, 右, 下)]。"""
    s = np.ascontiguousarray(img[::STEP, ::STEP])
    h, w = s.shape[:2]
    if w < 2 or h < 2:
        return []
    b, g, r = cv2.split(cv2.absdiff(s[:, 1:], s[:, :-1]))
    edge = np.ones((h, w + 1), np.uint8)
    edge[:, 1:w] = cv2.max(cv2.max(b, g), r) > EDGE
    at = np.flatnonzero(edge)
    run = np.flatnonzero(np.diff(at) >= MIN_W // STEP)
    y, x0 = np.divmod(at[run], w + 1)
    x1 = at[run + 1] % (w + 1)
    ok = (x0 > 0) & (x1 > x0)  # 贴着画面左边的多半是背景
    y, x0, x1 = y[ok], x0[ok], x1[ok]
    if not len(y):
        return []
    order = np.lexsort((y, x1, x0))
    y, x0, x1 = y[order], x0[order], x1[order]
    new = np.flatnonzero(np.r_[True, (np.diff(y) != 1) | (np.diff(x0) != 0) | (np.diff(x1) != 0)])
    rows = np.diff(np.r_[new, len(y)])
    out = []
    for i, n in zip(new, rows):
        box = (int(x0[i]) * STEP, int(y[i]) * STEP, int(x1[i]) * STEP, int(y[i] + n) * STEP)
        if MIN_H <= n * STEP <= MAX_H and box[2] - box[0] >= RATIO * n * STEP:
            out.append(box)
    return out


class Bars:
    """时刻是截到画面的 Unix 时间。"""

    def __init__(self):
        self._bars: list[Bar] = []
        self._found = -1e9

    def look(self, img: np.ndarray, ts: float) -> list[tuple[Bar, Move]]:
        """看一帧，返回这时该报的。"""
        self._bars = [b for b in self._bars if self._measure(b, img, ts)]
        moving = [b for b in self._bars if ts - b.changed <= TOGETHER_S and ts - b.born >= SURE_S]
        out = []
        if len(moving) >= MANY:
            for b in moving:
                b.series.restart()
        else:
            for b in moving:
                move = b.series.ask(ts)
                if move is not None:
                    out.append((b, move))
        if ts - self._found >= FIND_S or ts < self._found:
            self._found = ts
            self._add(find(img), img, ts)
        return out

    def _add(self, boxes: list, img: np.ndarray, ts: float) -> None:
        for l, t, r, b in boxes:
            t, b = self._height(img, l, t, r, b)
            if b - t > MAX_H:
                continue
            if any(abs(o.box[0] - l) <= 2 * STEP and o.box[1] < b and t < o.box[3] for o in self._bars):
                continue
            bar = Bar((l, t, r, b), self._start(img, l, t, b), 0, (), born=ts)
            fill = self._fill(bar, img)
            if fill < MIN_W // 2 or not self._stands_out(bar, img, 3, fill - 3):
                continue
            self._total(bar, img, fill)
            if bar.box[2] - l < MIN_W:
                continue
            bar.fill, bar.around = fill, self._around(bar, img)
            bar.series.add(ts, self._percent(bar))
            self._bars.append(bar)
        if len(self._bars) > KEEP:  # 动过的、颜色鲜艳的留下
            self._bars.sort(key=lambda b: (b.changed, int(b.color.max()) - int(b.color.min())), reverse=True)
            del self._bars[KEEP:]

    @staticmethod
    def _height(img: np.ndarray, l: int, t: int, r: int, b: int) -> tuple[int, int]:
        """圆角的条，找到的只是中间左右一样长的几行：往上、往下找到真正的边。"""
        cols, y = np.linspace(l + (r - l) // 4, r - (r - l) // 4, 5).astype(int), (t + b) // 2
        top, end = max(t - MAX_H, 0), min(b + MAX_H, img.shape[0])
        same = np.abs(img[top:end, cols].astype(np.int16) - img[y, cols]).max(axis=2).max(axis=1) <= OUTSIDE
        up, down = np.flatnonzero(~same[:y - top]), np.flatnonzero(~same[y - top:])
        return top + int(up[-1]) + 1 if len(up) else top, y + int(down[0]) if len(down) else end

    @staticmethod
    def _rows(bar: Bar, img: np.ndarray) -> np.ndarray:
        """条中间的几行：圆角和描边不看。"""
        _, t, _, b = bar.box
        skip = (b - t) // 4
        return img[t + skip:max(b - skip, t + skip + 1)]

    @staticmethod
    def _start(img, l, t, b) -> np.ndarray:
        return np.median(img[(t + b) // 2 - 1:(t + b) // 2 + 1, l + 3:l + 7].reshape(-1, 3), axis=0)

    def _fill(self, bar: Bar, img: np.ndarray) -> int:
        """从左边起填了多少像素。"""
        l = bar.box[0] + 3
        rows = self._rows(bar, img)[:, l:]
        if rows.shape[1] < 2:
            return 0
        edges = np.flatnonzero(_edges(rows))
        return 3 + (int(edges[0]) + 1 if len(edges) else rows.shape[1])

    @staticmethod
    def _stands_out(bar: Bar, img: np.ndarray, start: int, end: int) -> bool:
        """从左边数第 start 到 end 个像素这一段，和它上面、下面的颜色都不一样。动的背景里碰巧平滑的一条不是。"""
        l, t, _, b = bar.box
        cols = slice(l + start, l + max(end, start + 1))
        if t < 6 or b + 6 > img.shape[0]:
            return False
        inside = np.median(img[(t + b) // 2 - 1:(t + b) // 2 + 1, cols], axis=0)
        return all((np.abs(np.median(img[rows, cols], axis=0) - inside).max(axis=1) > OUTSIDE).mean() > 0.8
                   for rows in (slice(t - 6, t - 3), slice(b + 3, b + 6)))

    def _total(self, bar: Bar, img: np.ndarray, fill: int) -> None:
        """总长：填的和空的两段加起来。空的那一段和上面、下面的颜色都不一样；看不出有这样一段，就先当成现在是满的。"""
        l, t, r, b = bar.box
        x = l + fill + 4
        rows = self._rows(bar, img)
        full = l + fill
        known = False
        if x + 8 < img.shape[1] and t >= 6 and b + 6 <= img.shape[0]:
            other = (cv2.absdiff(rows[:, x:], np.repeat(rows[:, x:x + 1], rows.shape[1] - x, axis=1)).max(axis=2) > OUTSIDE).mean(axis=0) > 0.5
            edges = np.flatnonzero(other)  # 圆角的边是渐变的，相邻两列差得不多，所以和开头的颜色比
            end = x + (int(edges[0]) if len(edges) else 0)
            flat = end > x and cv2.absdiff(rows[:1, x:end], rows[-1:, x:end]).max() <= OUTSIDE  # 背景碰巧平滑的一段，上下多半不一样
            if end - x >= 8 and flat and self._stands_out(bar, img, x - l, end - l):
                full, known = end, True
        bar.box, bar.known = (l, t, full, b), known

    @staticmethod
    def _around(bar: Bar, img: np.ndarray) -> tuple:
        l, t, r, b = bar.box
        return img[max(t - 8, 0):max(t - 3, 0), l:r].copy(), img[b + 3:b + 8, l:r].copy()

    @staticmethod
    def _percent(bar: Bar) -> float:
        return round(100 * min(bar.fill / max(bar.box[2] - bar.box[0], 1), 1.0))

    def _covered(self, bar: Bar, img: np.ndarray, fill: int) -> bool:
        """缩短的那一段，上下的画面也变了，而没缩短的地方上下没变：是别的东西盖上来了。"""
        lo, hi = sorted((fill, bar.fill))
        hi = min(hi, bar.box[2] - bar.box[0])
        if hi - lo < 4:
            return False
        for old, new in zip(bar.around, self._around(bar, img)):
            if old.shape != new.shape or not old.size or lo < 4:
                continue
            d = cv2.absdiff(old, new).max(axis=(0, 2)) > COLOR
            if d[lo:hi].mean() > 0.5 and d[:lo].mean() < 0.1:
                return True
        return False

    def _measure(self, bar: Bar, img: np.ndarray, ts: float) -> bool:
        """量一次。返回还要不要盯着它。"""
        l, t, r, b = bar.box
        if r > img.shape[1] or b > img.shape[0]:
            return False
        color = self._start(img, l, t, b)
        fill = self._fill(bar, img)
        width = r - l
        recolored = np.abs(color - bar.color).max() > COLOR
        # 血条变短时常会换颜色；换了颜色，长度也差很多，就是没了或者被挡住了。左边的边也要还在
        left = _edges(self._rows(bar, img)[:, max(l - 3, 0):l + 4]).any()
        gone = recolored and (fill > bar.fill + 0.3 * width or not self._stands_out(bar, img, 3, fill - 3))
        if not left or gone or fill > 1.05 * width and bar.known or self._covered(bar, img, fill):
            bar.hid += 1
            return bar.hid < 4  # 只有一两次没量到（背景碰巧和它同色），不算消失过
        bar.hid, bar.color = 0, color
        if fill > width:  # 比见过的都长：以前的百分比不能再比
            bar.box, bar.series = (l, t, l + fill, b), Series(exact=False)
        old, new = bar.fill, fill
        bar.fill, bar.around = fill, self._around(bar, img)
        percent = self._percent(bar)
        if bar.series.value is None or abs(percent - bar.series.value) >= SMALLEST:
            bar.changed = ts if abs(old - new) >= 1 else bar.changed
            bar.series.add(ts, percent)
        else:
            bar.series.add(ts, bar.series.value)
        return True
