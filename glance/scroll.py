"""滚动网页时，报过的字只是换了位置，不再报一遍。

一次读到的字里，至少有 LINES 行是最近 KEEP_S 秒报过的，而且都往同一个方向挪了同样远：这是滚动，
这些行不报，新露出来的字照样报。只有一两行挪了位置的不算（聊天里又发了一句「好的」要照样报）。
"""

import collections
import threading

LINES = 3  # 至少这么多行一起挪
KEEP_S = 60.0  # 报过的字记这么多秒
KEEP_MAX = 500  # 最多记这么多行
NEAR = 6  # 挪的距离相差不超过这么多像素算「同样远」（OCR 的框会抖）


class ScrollFilter:
    def __init__(self):
        self._known: collections.OrderedDict[tuple, tuple[float, list[int]]] = collections.OrderedDict()  # (程序, 文字) -> (时间, 位置)
        self._lock = threading.Lock()

    def fresh(self, events: list, now: float) -> list:
        """events：这次确认了的 text 事件。返回要报的那些。"""
        with self._lock:
            while self._known and (len(self._known) > KEEP_MAX or now - next(iter(self._known.values()))[0] > KEEP_S):
                self._known.popitem(last=False)
            moved = {}
            for i, e in enumerate(events):
                old = self._known.get((e.app, e.text))
                if old is not None:
                    dx, dy = e.bbox[0] - old[1][0], e.bbox[1] - old[1][1]
                    if abs(dx) > NEAR or abs(dy) > NEAR:
                        moved[i] = (dx, dy)
            same = {i for i, (dx, dy) in moved.items()
                    if len({events[j].text for j, (a, b) in moved.items() if abs(a - dx) <= NEAR and abs(b - dy) <= NEAR}) >= LINES}
            for e in events:
                self._known.pop((e.app, e.text), None)
                self._known[(e.app, e.text)] = (now, e.bbox)
            return [e for i, e in enumerate(events) if i not in same]
