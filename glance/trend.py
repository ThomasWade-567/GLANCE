"""看懂数字在升、在降、掉得很快（v0.7）：发一个 trend 事件，如「右下的数字在升：43 → 120，用了 3 秒」。

单独的数字平时不报（figures.py）：多半是图标读错的，也可能是没写说明的验证码。这里不报某一个数，只报「同一个地方的数一直往一个方向走」，
读错的数字很难连着几次都往一个方向走。不分软件：车速、血量、下载进度都是同一套规则。进度条见 bars.py，判断升降用的是同一个 Series。

怎么做：刚出现的数先盯 NEW_S 秒，变过的一直盯到停下来；停着不动的只比像素，一变就马上接着盯。盯着的每隔 SAMPLE_S 秒从最新一帧裁出那一小块只认字（几毫秒），记下时刻和数值。
宁可少报：
- 突然跳得很远的数要再读到一次才信，一直乱跳的不报；少了或多了几位（120 → 12）多半是读漏了，要在新的位数上继续变才信；
- 升、降：连着变了 STEPS 次以上，一共变了 MIN_SHARE 以上；掉得很快：FAST_S 秒内少了 FAST_SHARE 以上；
- 同一个方向只报一次，掉头、或者停了 STILL_S 秒以后再动才算新的；一个地方一分钟最多 PER_MINUTE 次；
- 最近老是一会儿升一会儿降的（占用率、帧率这类抖动）不报，除非这一次比平时来回的幅度大得多；
- 每秒正好走 1（秒表、倒计时）、钟点、帧率、网速、延迟、处理器和显卡的数字，还有一位数（档位、剩几条命）不报；一列里好几个数一起变是列表在滚动，不报；
- 一位一位打出来的数字（4 → 48 → 482）不算升：那是在输入，可能是验证码。
隐私模式下另外：6 位以上又没有逗号的数不看；4、5 位没有任何说明的数，要全程一点一点变才报；遮过字的地方不看。
"""

import re
import threading
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from .figures import CALCULATORS, _DATE, _LONG_NUMBER, _TIME
from .i18n import tr
from .mask import HIDDEN, _shared, masking, same_row

RISE, FALL, DROP = "rise", "fall", "drop"

WINDOW_S = 30.0  # 只看最近这么多秒
STEPS = 3  # 升、降：至少连着变这么多次
MIN_SHARE = 0.13  # 一共变了多少（和较大的那个比）
MIN_CHANGE = 3.0
MIN_S = 1.0  # 至少看了这么久才说升降
FAST_S = 3.0
FAST_SHARE = 0.3
BACK = 0.04  # 中间往回走了不到这么多（和较大的那个比），不算掉头
STILL_S = 5.0  # 停了这么久，再动就算新的一次
GAP_S = 3.0  # 同一个地方两次报之间至少隔这么久
PER_MINUTE = 8
JUMP = 0.25  # 一次变这么多以上，要再读到一次才信
JUMP_LEAST = 12.0  # 但差不到这么多的都算一点一点变：车快停下时，39 到 27 也只隔了 0.25 秒
SLOWER = 2.5  # 隔得久才读到的，中间也变得更多：上面两条最多放宽到这么多倍

HISTORY = 12
WOBBLE = 0.02  # 一次变了不到这么多，掉头也不算抖动
FLIPS = 3  # 最近 HISTORY 次变化里掉头这么多次，算抖动
BEYOND = 5.0  # 抖动的数，一次变了平时来回幅度的这么多倍，才算真的在变：匀速时上下晃几下，不妨碍报后面的急刹车

SAMPLE_S = 0.25
REST = 3.0  # 认一轮花了 d 秒，至少歇 REST × d 秒
MAX_PLACES = 6  # 同时盯这么多个
KEEP_PLACES = 200
KEEP_NOISY = 50
SAME_PLACE = 0.4
GONE_S = 2.0  # 一个数这么久没读到，那里又读到了别的字，才算换掉了
NOISY_S = 60.0
STILL_PIXELS_S = 2.0  # 一个像素这么久没变过，再变才算「动了」：背景一直在动的地方，不能因此一直读
STILL_LEAST = 0.05  # 停着的像素至少占这么多：再少的多半是背景碰巧没动
MOVED_SHARE = 0.05  # 停着的像素里这么多动了，才接着盯
CHECK_S = 2.0  # 接着盯这么久，数没变就不盯了
CALM_S = 10.0  # 白盯了一次，这么久以内不再因为像素变了去读：整个画面都在动时，会一直读个不停
BLANK = 2  # 单独重读时连着这么多次没有数字、又过了 BLANK_S 秒，再出现的数差得远就当成另一个数
BLANK_S = 1.0
MOVED = 40  # 有像素差这么多才算变了
FORGET_S = 20.0  # 这么久没变过，就不再盯着读
NEW_S = 5.0  # 刚出现的数先盯这么久：等下一次整屏识别才发现它在变，车都加完速了
MISSES = 8  # 连着这么多次没读到数字，就不再盯着读
MIN_SCORE = 0.8
LABEL_CHARS = 12
TOGETHER_S = 1.5
COLUMN = 3  # 一列里有这么多个数一起变，是列表在滚动

_NUMBER = re.compile(r"(?<![\d.,])[-−]?(?:\d{1,3}(?:[,，]\d{3})+|\d+)(?:\.\d+)?(?![\d.,]*\d)")
_OVERLAY = re.compile(r"fps|帧|平均|average|(?<![a-z])avg|显卡|处理器|(?<![a-z])[cg]pu(?![a-z])", re.I)  # 性能监视、统计：同一排的数字都不看
_NOISY = re.compile(r"fps|(?<![a-z])ms(?![a-z])|[kmgt]?i?b/s|bps|帧|延迟|秒|分钟|显卡|处理器|(?<![a-z])[cg]pu(?![a-z])|(?<![a-z])(?:ping|sec(?:ond)?s?|min(?:ute)?s?|ago|s)(?![a-z])", re.I)


def numbers(text: str) -> list[float]:
    """一行字里的数。钟点、日期不算。"""
    text = _TIME.sub(" ", _DATE.sub(" ", text))
    return [float(re.sub("[,，]", "", m.group()).replace("−", "-")) for m in _NUMBER.finditer(text)]


def _digits(value: float) -> str:
    return re.sub(r"\D", "", f"{abs(value):g}")


def _lost_digits(a: float, b: float) -> bool:
    """a、b 一个是另一个少了几位：多半是有一次读漏了。"""
    a, b = _digits(a), _digits(b)
    return len(a) != len(b) and (a in b or b in a)


def _near(a: float, b: float, slower: float = 1.0) -> bool:
    return abs(a - b) <= max(JUMP * max(abs(a), abs(b)), JUMP_LEAST) * slower


def fmt(value: float) -> str:
    return f"{value:.10g}"


@dataclass
class Move:
    change: str  # rise / fall / drop
    start: float
    end: float
    seconds: float


@dataclass
class _Point:
    value: float
    first: float  # 第一次读到这个数的时刻
    last: float  # 最后一次还是这个数的时刻
    near: bool = True  # 是一点一点变过来的


class Series:
    """一个数先后的样子。时刻由调用方给（截到那一帧的时刻，秒）。"""

    def __init__(self, exact: bool = True, strict: bool = False):
        self.exact = exact  # 数是读出来的（会读漏几位）；False = 量出来的长度
        self.strict = strict  # 只信一点一点变的
        self.points: list[_Point] = []  # 先后不同的数
        self.last = 0.0  # 最近一次读到数的时刻
        self._doubt: list[tuple[float, float, float]] = []  # 还不敢信的：(时刻, 数, 离上一次读隔了多久)
        self._from = 0  # 这一次升降从 points 的第几个算起
        self._rested = False  # 这一次开始之前，停住了至少 STILL_S 秒
        self._said: str | None = None  # 这一次报过什么
        self._times: deque = deque(maxlen=PER_MINUTE)
        self._history: deque = deque(maxlen=HISTORY)  # 最近几次变化：(是不是一点一点变的, 变大了吗)
        self._turns: deque = deque(maxlen=2 * HISTORY)  # 停稳过以后的几次变化，太小的不算：变了多少

    @property
    def value(self) -> float | None:
        return self.points[-1].value if self.points else None

    def add(self, t: float, v: float) -> None:
        if self.points and t <= self.last:  # 晚到的旧画面
            return
        gap, self.last = t - self.last, t
        if not self.points:
            self.points.append(_Point(v, t, t))
            return
        now = self.points[-1]
        if v == now.value:
            self._doubt, now.last = [], t
            return
        before = self.points[-2] if len(self.points) > max(self._from, 0) + 1 else None
        if before is not None and v == before.value and now.first == now.last:  # 只闪了一下又变回来：刚才那次是读错了
            self.points.pop()
            if self._history:
                self._history.pop()
            self._doubt, before.last = [], t
            return
        lost = self.exact and _lost_digits(now.value, v)
        if not lost and _near(now.value, v, self._slower(gap)):
            self._doubt = []
            self._accept(t, v, gap)
            return
        doubt = self._doubt = self._doubt[-5:] + [(t, v, gap)]
        path = [now.value] + [x for _, x, _ in doubt]
        path = [b for a, b in zip([None] + path, path) if a != b][-4:]
        one_way = path == sorted(path) or path == sorted(path, reverse=True)
        if len(path) == 4 and one_way or not lost and len(doubt) >= 2 and _near(doubt[-2][1], v):  # 连着三次往一个方向走，或者又读到了一次
            self._doubt = []
            for t, v, gap in doubt if one_way else doubt[-2:]:
                if v != self.value:
                    self._accept(t, v, gap)
                else:
                    self.points[-1].last = t

    def _slower(self, gap: float) -> float:
        return 1.0 if self.strict else min(max(gap / (2 * SAMPLE_S), 1.0), SLOWER)

    def _accept(self, t: float, v: float, gap: float) -> None:
        old = self.points[-1]
        if t - old.first >= STILL_S:  # 停了一阵又动：算新的一次，从停住的那个数算起
            self.points, self._from, self._said, self._rested = [old], 0, None, True
            self._turns.clear()
        near = _near(old.value, v, self._slower(gap))
        self._history.append((near, v > old.value))
        if abs(v - old.value) > max(WOBBLE * max(abs(old.value), abs(v)), 1.0):
            self._turns.append(v - old.value)
        self.points.append(_Point(v, t, t, near))
        gone = sum(1 for p in self.points if p.last < t - WINDOW_S)
        self.points, self._from = self.points[gone:], max(self._from - gone, 0)
        self._turn()

    def _turn(self) -> None:
        """往回走得够多，就从最高（最低）的那个点重新算起。"""
        values = [p.value for p in self.points[self._from:]]
        now, top, low = values[-1], max(values), min(values)
        slack = max(BACK * max(abs(top), abs(low)), 1.0 if self.exact else 0.0)
        up = top - values[0] >= values[0] - low
        far = top - now if up else now - low
        if far > slack and len(values) > 2:
            best = top if up else low
            self._from += len(values) - 1 - values[::-1].index(best)
            self._said, self._rested = None, False

    def restart(self) -> None:
        """前面的变化不算数，从现在这个数重新看；报过的方向还记着。"""
        self.points, self._from, self._doubt, self._rested = self.points[-1:], 0, [], False
        self._history.clear()
        self._turns.clear()

    def ask(self, now: float) -> Move | None:
        """现在要不要报。报过的同一次不再报（在降之后又掉得很快的，再报一次）。"""
        run = self.points[self._from:]
        if len(run) < 2 or self.last - run[-1].first >= STILL_S:
            return None
        if self.exact and (self._ticking(run) or self._typed(run) or max(abs(p.value) for p in run) < 10):  # 只有一位数：档位、剩几条命
            return None
        jumps = sum(not p.near for p in run[1:])
        if self.strict and jumps:
            return None
        # 一步跳很远的：停稳过一阵才开始变的可以信（一下一下掉的血量），一直在换的可能只是碰巧
        trusted = self._rested or jumps <= (len(run) - 1) // 5 or self._even(run)
        move = self._fast(run, trusted) or (self._steady(run) if trusted else None)
        if move is None or move.change == self._said or self._said == DROP or self._quiet(now, move.change) or self._shaky(move):
            return None
        if move.change == FALL and self._speeding_down(run):  # 马上就够「掉得很快」了：等一下，只报那一句
            return None
        self._said = move.change
        self._times.append(now)
        return move

    @staticmethod
    def _even(run) -> bool:
        """很快地连着好几步都往一个方向走，每步大小差不多：低速时猛踩油门，每步都比原来的数大不少。隔几秒换一个的（验证码）不算。"""
        steps = [b.value - a.value for a, b in zip(run, run[1:])]
        size = sorted(abs(s) for s in steps)
        return len(steps) >= 5 and run[-1].first - run[0].last <= 1.5 * len(steps) and len({s > 0 for s in steps}) == 1 and size[-1] <= 2 * size[len(size) // 2]

    def _speeding_down(self, run) -> bool:
        t, end = run[-1].first, run[-1].value
        top = max(p.value for p in run if p.last >= t - 1.0)
        return self.last - t < 1.0 and (top - end) * (FAST_S + 1) >= FAST_SHARE * run[0].value

    def _shaky(self, move: Move) -> bool:
        """最近总是一会儿升、一会儿降（帧率这类抖动的数，或者被换来换去的数），这一次也没比平时变得多很多。"""
        legs: list[float] = []  # 每一趟往一个方向变了多少
        for step in self._turns:
            if legs and (legs[-1] > 0) == (step > 0):
                legs[-1] += step
            else:
                legs.append(step)
        usual = sorted(abs(leg) for leg in legs[:-1])
        return len(usual) >= FLIPS and abs(move.end - move.start) < BEYOND * usual[len(usual) // 2]

    def _quiet(self, now: float, change: str) -> bool:
        return bool(self._times) and (now - self._times[-1] < GAP_S and change != DROP or len(self._times) == PER_MINUTE and now - self._times[0] < 60)

    def _fast(self, run, trusted: bool) -> Move | None:
        t1, end = run[-1].first, run[-1].value
        top = max((p for p in run if p.last >= t1 - FAST_S), key=lambda p: p.value)
        if top.value <= 0 or top.value - end < max(FAST_SHARE * top.value, MIN_CHANGE):
            return None
        steps = len(run) - 1 - run.index(top)
        if steps >= STEPS:
            ok = trusted
        else:  # 一下子变的：这个数以前一直是一点一点动的才信
            near = [n for n, *_ in list(self._history)[:-steps]]
            ok = near.count(True) >= 2 * max(near.count(False), 1)
        return Move(DROP, top.value, end, t1 - top.last) if ok else None

    def _steady(self, run) -> Move | None:
        start, end, seconds = run[0].value, run[-1].value, run[-1].first - run[0].last
        if len(run) - 1 < STEPS or seconds < MIN_S or abs(end - start) < max(MIN_SHARE * max(abs(start), abs(end)), MIN_CHANGE):
            return None
        return Move(RISE if end > start else FALL, start, end, seconds)

    @staticmethod
    def _ticking(run) -> bool:
        """每秒正好走 1：秒表、倒计时。"""
        way = 1 if run[-1].value > run[0].value else -1
        early = [a.last - way * b.value for a, b in zip(run, run[1:])]  # 每个数都是在 a.last 到 b.first 之间换上的：隔得久一点才读到也认得
        late = [b.first - way * b.value for b in run[1:]]
        if len(run) > STEPS and max(early) <= min(late) + 0.3:
            return True
        run = run[1:]  # 第一个数是从什么时候开始的，不一定看到了
        if len(run) < 2:
            return False
        rate = (run[-1].value - run[0].value) / (run[-1].first - run[0].first)
        return 0.75 <= abs(rate) <= 1.3 and all(abs(run[0].value + rate * (p.first - run[0].first) - p.value) <= 1 for p in run)

    @staticmethod
    def _typed(run) -> bool:
        """一位一位打出来，或者一位一位删掉。"""
        d = [_digits(p.value) for p in run]
        return all(a != b and (a.startswith(b) or b.startswith(a)) for a, b in zip(d, d[1:]))


def _letters(text: str) -> set[str]:
    return {ch.lower() for ch in text if ch.isalpha()}


@dataclass
class _Place:
    box: tuple  # 虚拟桌面坐标 (左, 上, 右, 下)
    values: list[float]  # 这一行里的每个数
    event: object  # 最近一次读到它的 text 事件
    label: str
    series: list[Series]
    seen: float
    changed: float | None = None  # 最近一次变的时刻；None = 还没变过
    poked: float | None = None  # 那一小块画面最近一次变的时刻：读不到数字也要去看一眼；None = 不盯
    pixels: np.ndarray | None = None
    look: np.ndarray | None = None  # 那一小块画面，每个像素停着时的样子
    since: np.ndarray | None = None  # 每个像素从什么时刻起是这个样子
    checked: float = 0.0  # 最近一次比像素的时刻
    woken: float = -1e9  # 最近一次因为像素变了接着盯的时刻
    tried: float = -1e9
    misses: int = 0

    def replaced(self, text: str, values: list[float]) -> bool:
        """这里换成了别的东西（换了一页）：数一下子差很远，原来同一行里的字也一个都没剩下。"""
        old = _letters(self.event.text)
        return len(old) >= 2 and not old & _letters(text) and any(not _near(a, b) for a, b in zip(self.values, values))


@dataclass
class Found:
    """要报的一条。event：它所在那一行的 text 事件（位置、程序）。"""

    move: Move
    label: str
    event: object
    ts: float


class Trends:
    """盯着屏幕上会变的数字。时刻都是截到画面的 Unix 时间，除了 due 的 now（time.monotonic()）。"""

    def __init__(self):
        self._places: list[_Place] = []
        self._noisy: list[tuple[tuple, float]] = []  # 帧率这类行在哪里、最近一次读到的时刻：图标挡住一截、少读几个字时也认得
        self._overlay: list[tuple[tuple, float]] = []  # 性能监视的那几行
        self._next = 0.0
        self._lock = threading.Lock()

    def see(self, events: list, ts: float, area=None, cut=lambda box: False, risky=lambda text, box: False) -> None:
        """一块区域里读到的各行（已经遮挡过）。area：变了的地方（只有一两行高时才给）；cut(框)：这行字被切断了；
        risky(字, 框)：可能是验证码的半行，不看。"""
        if area is not None:
            with self._lock:
                for p in self._places:
                    if same_row(p.box, area):
                        p.poked = ts
        for e in events:
            box = _ltrb(e.bbox)
            if cut(box) or e.app in CALCULATORS:  # 半行字不算；计算器里的数是算出来的，不是在升降
                continue
            values = self._values(e.text)
            ok = values and (e.confidence is None or e.confidence >= MIN_SCORE) and not e.secret and not risky(e.text, box)
            label = _label(e, events)
            with self._lock:
                if _OVERLAY.search(e.text):
                    self._overlay = [n for n in self._overlay if not same_row(n[0], box)][-KEEP_NOISY:] + [(box, ts)]
                if _NOISY.search(e.text) or _NOISY.search(label):
                    self._noisy = [n for n in self._noisy if not same_row(n[0], box)][-KEEP_NOISY:] + [(box, ts)]
                ok = ok and not any(same_row(b, box) and ts - t < NOISY_S for b, t in self._noisy) \
                    and not any(_beside(b, box) and ts - t < NOISY_S for b, t in self._overlay)
                place = next((p for p in self._places if self._same(p, box)), None)
                if not ok:
                    hidden = HIDDEN in e.text or e.secret
                    if place is not None and (hidden or not numbers(e.text) and ts - place.seen >= GONE_S):  # 那里换成了别的字
                        self._places.remove(place)
                    continue
                if place is not None and len(place.values) != len(values) and ts - place.seen < GONE_S:
                    continue
                if place is not None and ts > place.seen and place.replaced(e.text, values):
                    self._places.remove(place)
                    place = None
                if place is None or len(place.values) != len(values):
                    if place is not None:
                        self._places.remove(place)
                    self._places = self._places[-KEEP_PLACES:] + [_Place(box, values, e, label, self._series(e.text, values), ts,
                                                                             poked=ts - FORGET_S + NEW_S)]
                    place = self._places[-1]
                if 1.5 * (box[3] - box[1]) >= place.box[3] - place.box[1] or place.misses >= MISSES:  # 只框出了一部分的，不换掉原来的框
                    place.box, place.event = box, e
                place.label = label or place.label
                self._feed(place, values, ts)

    @staticmethod
    def _same(p: _Place, box) -> bool:
        """叠了一大块才是同一处：旁边的单位、上面的档位，框常会碰到一点。"""
        return same_row(p.box, box) and max(_shared(p.box, box), _shared(box, p.box)) >= SAME_PLACE

    @staticmethod
    def _values(text: str) -> list[float]:
        if HIDDEN in text or _NOISY.search(text):
            return []
        if masking() and _LONG_NUMBER.search(_DATE.sub(" ", text)):
            return []
        found = numbers(text)
        # 三个以上多半是坐标、列表；上百万的多半是坐标的逗号被当成了千位逗号
        return found if len(found) <= 2 and all(abs(v) < 1e6 for v in found) else []

    @staticmethod
    def _series(text: str, values: list[float]) -> list[Series]:
        bare = not any(ch.isalpha() or ch in "%％/¥￥$€£,，." for ch in text)
        return [Series(strict=masking() and bare and abs(v) >= 1000) for v in values]

    @staticmethod
    def _feed(p: _Place, values: list[float], ts: float) -> None:
        if ts < p.seen:  # 整屏识别慢，等它读完，这里已经单独读到更新的了
            return
        if p.misses >= BLANK and ts - p.seen >= BLANK_S and any(not _near(a, b) for a, b in zip(p.values, values)):
            p.series = [Series(strict=s.strict) for s in p.series]
        p.seen, p.misses = ts, 0
        if values != p.values:
            p.values, p.changed, p.poked = values, ts, ts
        for s, v in zip(p.series, values):
            s.add(ts, v)

    def watch(self, crop, ts: float) -> None:
        """停着的数，画面一变就马上接着盯：等整屏识别读到时，掉得快的早就掉完了。crop(框) = 那里现在的像素，不认字，很快。
        背景在动时，只看一直没动的那些像素（字的笔画）。"""
        with self._lock:
            for p in self._places:
                now = crop(p.box)
                if not now.size:
                    continue
                if p.look is None or p.look.shape != now.shape:
                    p.look, p.since, p.checked = now.copy(), np.full(now.shape[:2], ts), ts
                    continue
                x, y, z = cv2.split(cv2.absdiff(p.look, now))
                moved = cv2.max(cv2.max(x, y), z) > MOVED
                if moved.any():
                    still = p.checked - p.since >= STILL_PIXELS_S
                    fresh = p.changed is not None and ts - p.changed < CALM_S
                    if still.mean() >= STILL_LEAST and (moved & still).sum() > max(MOVED_SHARE * still.sum(), 4) and (fresh or ts - p.woken >= CALM_S):
                        for s, v in zip(p.series, p.values):  # 到刚才为止都还是原来的数
                            if s.value == v:
                                s.add(p.checked, v)
                        p.woken, p.misses, p.pixels = ts, 0, None
                        p.poked = max(p.poked or 0.0, ts - FORGET_S + CHECK_S)
                    p.look[moved], p.since[moved] = now[moved], ts
                p.checked = ts

    def due(self, now: float, ts: float) -> list[tuple[_Place, tuple]]:
        """这一轮要重读的几处：[(地方, 重读的框)]。读完交给 took 和 read。"""
        with self._lock:
            if now < self._next:
                return []
            self._places = [p for p in self._places if ts - p.seen < 10 * FORGET_S]
            live = [p for p in self._places if p.poked is not None and ts - p.poked < FORGET_S
                    and p.misses < MISSES and now - p.tried >= SAMPLE_S]
            live = sorted(live, key=lambda p: (p.changed is None, p.tried))[:MAX_PLACES]  # 真在变的先读
            for p in live:
                p.tried = now
            if live:
                self._next = now + SAMPLE_S / 2
        out = []
        for p in live:
            l, t, r, b = p.box
            h = b - t
            out.append((p, (round(l - 0.8 * h), round(t - 0.15 * h), round(r + 0.8 * h), round(b + 0.15 * h))))
        return out

    def took(self, now: float, seconds: float) -> None:
        self._next = max(self._next, now + REST * seconds)

    def read(self, place: _Place, pixels: np.ndarray, ts: float, ocr, risky=lambda text, box: False) -> None:
        """重读一处。ocr(图) 返回 (字, 把握)。画面没变就不用认。"""
        if place.pixels is not None and place.pixels.shape == pixels.shape and np.array_equal(place.pixels, pixels):
            with self._lock:
                self._feed(place, place.values, ts)
            return
        text, score = ocr(pixels)
        values = self._values(text)
        with self._lock:
            if score is None or score < MIN_SCORE or len(values) != len(place.values) or risky(text, place.box) or place.replaced(text, values):
                place.misses, place.pixels = place.misses + 1, None
            else:
                place.pixels = pixels.copy()
                self._feed(place, values, ts)

    def found(self, now: float) -> list[Found]:
        """现在该报的。"""
        out = []
        with self._lock:
            moving = [p for p in self._places if p.changed is not None and p.seen - p.changed <= STILL_S]
            for q in [q for p in moving for q in self._scrolled(p, moving)]:
                for s in q.series:
                    s.restart()
            for p in moving:
                column = [q for q in moving if q.box[0] < p.box[2] and p.box[0] < q.box[2] and abs(q.changed - p.changed) <= TOGETHER_S
                          and _alike(p.box, q.box)]
                if len(column) >= COLUMN:  # 列表在滚动：这几处前面读到的都不算
                    for q in column:
                        for s in q.series:
                            s.restart()
                    continue
                moves = []
                for s in p.series:
                    move = s.ask(now)
                    if move is not None and move not in moves:  # 同一行里写了两遍的数只报一次
                        moves.append(move)
                        out.append(Found(move, p.label, p.event, p.seen))
        return out

    @staticmethod
    def _scrolled(p: _Place, moving: list) -> list:
        """带行号的内容滚过去了：几处不同的数一起变，变了的又正好一样多（滚了几行）。不用上下对齐，也不用挨着。"""
        def steps(q):
            return {(s.points[-1].value - s.points[s._from].value, s.points[-1].value) for s in q.series if s.points}

        mine = [(d, v) for d, v in steps(p) if d]
        same = [q for q in moving if q is p or abs(q.changed - p.changed) <= TOGETHER_S and _alike(p.box, q.box)
                and any(d == e and v != w for d, v in mine for e, w in steps(q))]
        return same if len(same) >= COLUMN else []


def _beside(a, b) -> bool:
    """在同一排，隔得不远。"""
    h = max(a[3] - a[1], b[3] - b[1])
    return abs(a[1] + a[3] - b[1] - b[3]) < h and max(a[0], b[0]) - min(a[2], b[2]) <= 8 * h


def _alike(a, b) -> bool:
    """两个框的字差不多大。车速和它上面的小档位不是一列。"""
    a, b = a[3] - a[1], b[3] - b[1]
    return max(a, b) <= 1.4 * min(a, b)


def _ltrb(bbox) -> tuple:
    x, y, w, h = bbox
    return x, y, x + w, y + h


def _label(e, events: list) -> str:
    """这个数旁边写着什么：同一行里的字，或者左右、上下紧挨着的一行短字。没有是空的。"""
    own = " ".join(_NUMBER.sub(" ", _TIME.sub(" ", e.text)).split()).strip("/|-:： ")
    if any(ch.isalpha() or ch == "%" for ch in own):
        return own[:2 * LABEL_CHARS]
    l, t, r, b = _ltrb(e.bbox)
    h, best = b - t, None
    for o in events:
        if o is e or HIDDEN in o.text or len(o.text) > LABEL_CHARS or numbers(o.text) or sum(ch.isalpha() for ch in o.text) < 1:
            continue
        ol, ot, or_, ob = _ltrb(o.bbox)
        if ot < b and t < ob:
            gap = max(ol - r, l - or_, 0) / 2
        elif ol < r and l < or_:
            gap = max(ot - b, t - ob, 0)
        else:
            continue
        if gap <= h and (best is None or gap < best[0]):
            best = (gap, o.text.strip())
    return best[1] if best else ""


def sentence(e: dict, where: str, language=tr) -> str:
    """一条 trend 事件写成一句短话。where：位置的叫法；language：换成别的就能固定用英文。"""
    if e["what"] == "color":
        from .colors import words

        near = language("（旁边写着「{l}」）", " (next to \"{l}\")", l=e["label"]) if e.get("label") else ""
        return language("{where}的一小块{near}变了颜色：{a} → {b}", "A spot at the {where}{near} changed color: {a} → {b}",
                        where=where, near=near, a=words(e["from_color"], language), b=words(e["to_color"], language))
    verb = {RISE: language("在升", "is rising"), FALL: language("在降", "is falling"), DROP: language("掉得很快", "is dropping fast")}[e["change"]]
    bar = e["what"] == "bar"
    name = language("进度条", "bar") if bar else language("数字", "number")
    near = language("（旁边写着「{l}」）", " (next to \"{l}\")", l=e["label"]) if e.get("label") else ""
    unit = "%" if bar else ""
    return language("{where}的{name}{near}{verb}：{a} → {b}，用了 {s:g} 秒", "The {where} {name}{near} {verb}: {a} → {b} in {s:g} s",
                    where=where, name=name, near=near, verb=verb, a=fmt(e["start"]) + unit, b=fmt(e["end"]) + unit, s=e["seconds"])


def english(e: dict) -> str:
    """给 AI 的文字固定用英文，不跟着界面语言变。"""
    return sentence(e, e["region"].replace("_", "-"), lambda zh, en, **values: en.format(**values) if values else en)
