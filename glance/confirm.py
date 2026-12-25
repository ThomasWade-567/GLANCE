"""两次确认：OCR 新读到的一行字，要连续两轮都看到才报（配置 "ocr_confirm"，默认 2，1 = 读到就报）。

游戏、视频这类一直在动的画面，变化区域等不到停稳，最多等 2 秒就强制识别一次（见 change.py）。
这时读到的常常是动画中间的一帧：字还没显示完、被特效盖住，读出来是错字。
确认就是为了挡掉这种只闪过一下的结果。

「同一行」= 去掉空白后文字一样，中心点相差不超过行高（至少 8 像素）。
「一轮看到」算下面任一种：
0. 停稳了才来识别的区域（Region.still）：像素已经连着几帧没变，读到就算两轮。没停稳的区域会带着 GAP 秒后的样子，马上再读一遍（按 1 算）。
   这两条都只看截屏那一刻前后的画面：识别可能要好几秒，等读完再看最新一帧，字早就换了，读对的也会被扔掉。
1. 识别线程又读了这块地方（重新 OCR，或者像素一模一样、直接用了缓存的结果），同一位置读到同样的字；
2. 识别线程下一次轮询时（至少隔 GAP 秒），最新一帧里这行字的像素和读到它时一模一样。
   一模一样的像素再 OCR 一次结果也一样（和缓存同一个道理），所以不用真的再读。
   静止的字只会被识别一次（停稳后分析线程不会再交给 OCR），靠这一条确认，最多晚 GAP 秒左右。
否定：识别线程又读了这块地方（这行字的中心在新区域里），却没读到它 → 字变了或者没了，丢掉。
像素变了、又一直没被重新读（比如变化还没停稳）：等着，超过 TTL 秒还没确认就丢掉。

时间都由调用方传进来（time.monotonic()），测试里可以随便给。多个识别线程共用一个，内部加锁。
"""

import threading
from dataclasses import dataclass
from typing import Any

import numpy as np

NEED = 2  # 默认要看到几轮
GAP = 0.1  # 读到后至少隔这么多秒，才拿最新一帧对比像素（算第二轮）
TTL = 5.0  # 这么多秒都没确认也没被否定，就丢掉（比 change.py 的 max_wait 2 秒长）
MIN_TOL = 8  # 「同一位置」：中心点相差不超过行高，至少这么多像素

Box = tuple[int, int, int, int]  # (左, 上, 右, 下)，截图里的像素坐标


@dataclass
class _Pending:
    key: str  # 去掉空白的文字
    box: Box
    crop: np.ndarray  # 读到时这行字的像素
    payload: Any  # 确认后原样返回（管线里是 TextEvent）
    seen: int
    first: float
    last: float  # 最近一次看到的时刻


def _norm(text: str) -> str:
    return "".join(str(text).split())


def _center(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _near(a: Box, b: Box) -> bool:
    tol = max(MIN_TOL, a[3] - a[1], b[3] - b[1])
    (ax, ay), (bx, by) = _center(a), _center(b)
    return abs(ax - bx) <= tol and abs(ay - by) <= tol


def _slid(a: Box, b: Box) -> bool:
    """b 是不是 a 在同一行往左飘过去的。"""
    tol = max(MIN_TOL, a[3] - a[1], b[3] - b[1])
    return _center(b)[0] < _center(a)[0] - tol and abs(_center(a)[1] - _center(b)[1]) <= tol / 2


class Confirmer:
    def __init__(self, need: int = NEED, gap: float = GAP, ttl: float = TTL):
        self.need = max(1, need)
        self.gap = gap
        self.ttl = ttl
        self._pending: list[_Pending] = []
        self._lock = threading.Lock()

    @property
    def pending(self) -> int:
        """还在等确认的行数。"""
        return len(self._pending)

    def read(self, rect: Box, found: list[tuple[str, Box, np.ndarray, Any]], now: float, slid=None, rounds: int = 1) -> list:
        """一轮识别的结果。rect：这一轮读的区域；found：[(文字, 框, 这行字的像素, payload)]。
        返回这一轮确认了的 payload（need = 1 时就是全部）。rounds：这次识别算看到几轮。

        slid 给出时（内容标签里有弹幕这一种）：同样的字在同一行往左挪了，也算又看到，并调用 slid(payload)。"""
        if self.need <= 1:
            return [f[3] for f in found]
        with self._lock:
            touched = []  # 这一轮看到的（新的和再次看到的）
            for text, box, crop, payload in found:
                key = _norm(text)
                same = [p for p in self._pending if p.key == key and not any(p is q for q in touched)]
                old = next((p for p in same if _near(p.box, box)), None)
                if old is None and slid is not None:
                    old = next((p for p in same if _slid(p.box, box)), None)
                    if old is not None:
                        slid(payload)
                if old is None:
                    old = _Pending(key, box, crop, payload, 0, now, now)
                    self._pending.append(old)
                else:  # 再次看到：换成这次读到的（位置、时间更新）
                    old.box, old.crop, old.payload = box, crop, payload
                old.seen += rounds
                old.last = now
                touched.append(old)
            l, t, r, b = rect
            keep = []
            for p in self._pending:
                cx, cy = _center(p.box)
                if not any(p is q for q in touched) and l <= cx < r and t <= cy < b:
                    continue  # 这块地方重新读过，却没有它：否定
                keep.append(p)
            self._pending = keep
            return self._take()

    def check(self, pixels: np.ndarray | None, now: float) -> list:
        """拿最新一帧（整张截图）对比还在等的行：像素一模一样算又看到一轮。返回确认了的 payload。"""
        if not self._pending:
            return []
        with self._lock:
            keep = []
            for p in self._pending:
                if now - p.last >= self.gap and pixels is not None and _same(pixels, p.box, p.crop):
                    p.seen += 1
                    p.last = now
                if p.seen < self.need and now - p.first > self.ttl:
                    continue  # 太久没确认：丢掉
                keep.append(p)
            self._pending = keep
            return self._take()

    def _take(self) -> list:
        """取出够数的（调用方已经拿着锁）。"""
        done = [p for p in self._pending if p.seen >= self.need]
        if done:
            self._pending = [p for p in self._pending if p.seen < self.need]
        return [p.payload for p in done]


def _same(pixels: np.ndarray, box: Box, crop: np.ndarray) -> bool:
    l, t, r, b = box
    if l < 0 or t < 0:
        return False
    now = pixels[t:b, l:r]
    return now.shape == crop.shape and np.array_equal(now, crop)
