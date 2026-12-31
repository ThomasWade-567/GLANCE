"""变化检测：把画面切成小格子，和上一帧比较，找出变了的区域。

为了够快（4K 下每帧目标 3 毫秒以内），先把画面缩到 1/4 大小、变成灰度，
再按格子比较（全程用 uint8，不用小数）。

文字通常是「出现后停住」的（弹窗、聊天消息、字幕），所以变化的区域要等它
停稳（连续 settle 秒没再变）才交给 OCR。一直在动的区域（视频、游戏、闪烁的光标）
最多等 max_wait 秒也会识别一次，避免永远等下去，同时把频率降下来。

停稳是按时间算的，和截屏快慢无关：画面不再有新帧时，调用 poll() 也能让区域停稳。
"""

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # (左, 上, 右, 下)，像素坐标


class ChangeTracker:
    def __init__(
        self,
        cell: int = 32,
        threshold: float = 4.0,
        pad: int = 8,
        max_wait: float = 2.0,
        settle: float = 0.15,
        scale: int = 4,
    ):
        """
        cell:      格子边长（原图像素）。要能被 scale 整除。
        threshold: 缩小后的格子内平均亮度差超过多少算「变了」（0~255）。
                   缩小会把细小的笔画抹淡，所以比 v0.2 的 8 低；
                   实测 4 对小字（数字变化）的灵敏度和 v0.2 基本一样。
        pad:       每个区域向外多留几像素，避免把字切掉。
        max_wait:  区域一直在变时，最多等几秒就强制识别一次。
        settle:    区域连续这么多秒没变才算停稳。
        scale:     比较前把画面缩小几倍。
        """
        self.cell = cell
        self.threshold = threshold
        self.pad = pad
        self.max_wait = max_wait
        self.settle = settle
        self.scale = scale
        self.moving: set[Box] = set()  # 最近一次给出的区域里，还没停稳、等太久被强制识别的
        self.changed = False  # 最近一次 update() 有没有格子变了（自适应帧率用）
        self._small = cell // scale  # 缩小后每个格子的边长
        self._prev: np.ndarray | None = None  # 上一帧缩小后的灰度图
        self._size = (0, 0)  # 原图 (宽, 高)
        self._dirty_since: np.ndarray | None = None  # 每格开始变化的时间，没变化为 inf
        self._last_change: np.ndarray | None = None  # 每格最近一次变化的时间

    @property
    def pending(self) -> bool:
        """还有没停稳、等着识别的区域吗。"""
        return self._dirty_since is not None and bool(np.isfinite(self._dirty_since).any())

    def reset(self) -> None:
        """忘掉以前的画面：下一帧当作第一帧，整个重新识别。"""
        self._prev = self._dirty_since = self._last_change = None

    def update(self, frame: np.ndarray, now: float, dirty: list[Box] | None = None) -> list[Box]:
        """输入新的一帧（BGR uint8），返回「已经停稳、可以识别」的区域。

        dirty：后端告诉我们哪些地方可能变了；给了就只比较这些地方覆盖到的格子。
        """
        h, w = frame.shape[:2]
        rows, cols = max(h // self.cell, 1), max(w // self.cell, 1)

        if self._prev is None or self._size != (w, h):
            # 第一帧：整个屏幕都当作「刚变过、已经停住」，立刻识别一次
            self._size = (w, h)
            self._prev = self._shrink(frame, rows, cols)
            self._dirty_since = np.full((rows, cols), float(now))
            self._last_change = np.full((rows, cols), -np.inf)
            self.changed = True
            return self._ready(now, np.zeros((rows, cols), dtype=bool))

        changed = np.zeros((rows, cols), dtype=bool)
        for r0, c0, r1, c1 in self._cells_of(dirty, rows, cols):
            y0, y1, x0, x1 = r0 * self.cell, r1 * self.cell, c0 * self.cell, c1 * self.cell
            small = self._shrink(frame[y0:y1, x0:x1], r1 - r0, c1 - c0)
            s = self._small
            prev = self._prev[r0 * s : r1 * s, c0 * s : c1 * s]
            diff = cv2.absdiff(small, prev)
            # 每个格子的平均差：再缩成「一个格子一个像素」
            per_cell = cv2.resize(diff, (c1 - c0, r1 - r0), interpolation=cv2.INTER_AREA)
            changed[r0:r1, c0:c1] = per_cell > self.threshold
            prev[...] = small

        newly = changed & np.isinf(self._dirty_since)
        self._dirty_since[newly] = now
        self._last_change[changed] = now
        self.changed = bool(changed.any())
        return self._ready(now, changed)

    def moving_share(self, box: Box, now: float, within: float = 1.0) -> float:
        """box 里最近 within 秒变过的格子占多少（0~1）。"""
        if self._last_change is None:
            return 0.0
        rows, cols = self._last_change.shape
        cells = self._cells_of([box], rows, cols)
        if not cells:
            return 0.0
        r0, c0, r1, c1 = cells[0]
        return float((self._last_change[r0:r1, c0:c1] > now - within).mean())

    def settled(self, box: Box, now: float) -> bool:
        """box 里现在没有正在变的、也没有等着停稳的格子。"""
        if self._last_change is None:
            return False
        for r0, c0, r1, c1 in self._cells_of([box], *self._last_change.shape):
            if np.isfinite(self._dirty_since[r0:r1, c0:c1]).any() or now - self._last_change[r0:r1, c0:c1].max() < self.settle:
                return False
        return True

    def poll(self, now: float) -> list[Box]:
        """没有新帧时调用：画面没变，看看有没有区域已经停稳了。"""
        if self._dirty_since is None:
            return []
        self.changed = False
        return self._ready(now, None)

    # ---- 内部 ----

    def _shrink(self, img: np.ndarray, rows: int, cols: int) -> np.ndarray:
        """只取整格子的部分，缩小 scale 倍，转成灰度（uint8）。"""
        s = self._small
        img = img[: rows * self.cell, : cols * self.cell]
        small = cv2.resize(img, (cols * s, rows * s), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def _cells_of(self, dirty: list[Box] | None, rows: int, cols: int):
        """dirty 覆盖到的格子范围 [(行起, 列起, 行止, 列止)]（止不含）；None = 整个画面。"""
        if dirty is None:
            return [(0, 0, rows, cols)]
        out = []
        for left, top, right, bottom in dirty:
            r0, c0 = max(top // self.cell, 0), max(left // self.cell, 0)
            r1, c1 = min(-(-bottom // self.cell), rows), min(-(-right // self.cell), cols)
            if r0 < r1 and c0 < c1:
                out.append((r0, c0, r1, c1))
        return out

    def _ready(self, now: float, changed: np.ndarray | None) -> list[Box]:
        rows, cols = self._dirty_since.shape
        w, h = self._size
        dirty = np.isfinite(self._dirty_since)
        ready = []
        self.moving = set()
        for r0, c0, r1, c1 in _connected_boxes(dirty):
            block = (slice(r0, r1 + 1), slice(c0, c1 + 1))
            settled = now - self._last_change[block].max() >= self.settle
            waited = now - self._dirty_since[block].min()
            if not settled and waited < self.max_wait:
                continue
            self._dirty_since[block] = np.inf
            ready.append(self._to_pixels(r0, c0, r1, c1, rows, cols, w, h))
            if not settled:
                self.moving.add(ready[-1])
        return ready

    def _to_pixels(self, r0, c0, r1, c1, rows, cols, w, h) -> Box:
        c, p = self.cell, self.pad
        left = max(c0 * c - p, 0)
        top = max(r0 * c - p, 0)
        right = w if c1 == cols - 1 else min((c1 + 1) * c + p, w)
        bottom = h if r1 == rows - 1 else min((r1 + 1) * c + p, h)
        return (left, top, right, bottom)


def _connected_boxes(mask: np.ndarray) -> list[tuple[int, int, int, int]]:
    """把相邻（含斜对角）的格子连成一块，返回每块的 (行起, 列起, 行止, 列止)（都含）。"""
    if not mask.any():
        return []
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    boxes = []
    for x, y, w, h, _area in stats[1:]:  # 第 0 个是背景
        boxes.append((int(y), int(x), int(y + h - 1), int(x + w - 1)))
    return boxes
