"""没有文字的一行里，哪些数字值得报：计算结果、价格、百分比、日期。

以前少于 2 个字母或汉字的行一律不报，计算器的结果、价格就看不到。现在按写法挑：
- 报：带千位逗号、小数点、货币符号、百分号、「元」的数，和日期（53,376、¥128、15%、2026/12/23）。
- 报：后面跟着常见单位的数（120 辆、18°C、35 kg），最多 5 位：再长的可能是验证码。时间单位不算，多半是倒计时。
- 不报：钟表和播放进度（12:34）。
- 没有任何标记的一串数字（1250）：只有计算器里的才报。别处的可能是验证码、CVV，旁边没有说明时 mask.py 认不出来；
  实测看整个窗口的字也分不清：身份验证器里常常只有账号名和数字。而且单独的数字多半是图标、弹幕读错的。
一直在跳的数字（帧率、倒计时、下载百分比）也不报：同一个地方的数字停住 HOLD_S 秒才报，只报最后那个。

一行字里只有数字变了（「已处理 1000 个」变成 1083），变化的只有那一小块，读到的是「083」或「理1083个」这种半行，
既看不懂，也看不到前面的「验证码」三个字、遮不住。这种由 Updates 管：先不报，停住 QUIET_S 秒后把整行重新读一遍再报。
- 一直在变的（秒表、帧率）停不下来，就一直不报；隔几秒变一次的，同一个地方 EVERY_S 秒最多报一次，报最新的那个；
- 只有钟点（14:35）或「3 分钟前」变了，不报；
- 像验证码的不报：6 位以上、没有逗号的数字，整个换掉了（计数只变后面几位）。遮挡认不出没有说明的验证码，这里不能帮它漏出去。完整模式不管这条。
"""

import re
import threading
import unicodedata
from dataclasses import dataclass

import cv2
import numpy as np

from .mask import HIDDEN, UNIT, masking, same_row

HOLD_S = 1.0
MIN_SCORE = 0.8  # 小图标常被读成数字，把握不高的不要
CALCULATORS = {"calculatorapp.exe", "calc.exe"}  # 这些程序里的数字都是计算结果
SPARE_DIGITS = 2  # 去掉认得的写法后，最多还能剩几个数字

_NUMBER = r"\d{1,3}(?:[,，]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_DATE = re.compile(r"(?:19|20)\d\d([-/.])\d{1,2}\1\d{1,2}(?!\d)")
_TIME = re.compile(r"(?<!\d)\d{1,2}[:：]\d{2}(?:[:：]\d{2})?(?!\d)")
_MARKED = re.compile(rf"[¥￥$€£]\s*(?:{_NUMBER})|(?:{_NUMBER})\s*[%％元]"
                     r"|(?<![\d,，.])\d{1,3}(?:[,，]\d{3})+(?:\.\d+)?(?![\d,，])|(?<![\d.])\d+\.\d+(?![\d.])")

_UNIT = re.compile(rf"(?<![\d.,，A-Za-z])\d{{1,5}}(?:\.\d+)?\s*{UNIT}")

_BARE = re.compile(r"[-−=\s]*\d{2,}\s*")


def worth(text: str, score: float | None, app: str = "") -> bool:
    """这行没有文字的内容要不要报。app：它在哪个程序里。"""
    if score is not None and score < MIN_SCORE:
        return False
    if app in CALCULATORS and _BARE.fullmatch(text):
        return True
    rest, dates = _DATE.subn(" ", text)
    rest = _TIME.sub(" ", rest)
    rest, marked = _MARKED.subn(" ", rest)
    rest, units = _UNIT.subn(" ", rest)
    return bool(dates or marked or units) and sum(ch.isdigit() for ch in rest) <= SPARE_DIGITS


class Hold:
    """数字先留 HOLD_S 秒：这段时间里同一个地方又读到别的数字，就换成新的、重新计时。"""

    def __init__(self):
        self._waiting: list[tuple[float, object]] = []  # (读到的时刻, text 事件)
        self._lock = threading.Lock()

    def add(self, event, now: float) -> None:
        with self._lock:
            self._waiting = [w for w in self._waiting if not _same_place(w[1].bbox, event.bbox)] + [(now, event)]

    def due(self, now: float) -> list:
        with self._lock:
            out = [e for t, e in self._waiting if now - t >= HOLD_S]
            self._waiting = [w for w in self._waiting if now - w[0] < HOLD_S]
            return out


def _same_place(a, b) -> bool:
    """两个框 [x, y, w, h] 有重叠。数字变长变短时左右会挪，所以不比中心点。"""
    return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


QUIET_S = 2.0
EVERY_S = 30.0
ABOVE, BELOW = 4.0, 1.5  # 重读时，上面、下面多带几倍行高：和 mask.py 里说明离验证码的最远距离一样
TOGETHER = 400  # 上下相差不到这么多像素的，一次读完
MOVED = 40  # 有像素的亮度差超过这么多，才算又变了（录像、远程桌面有轻微的压缩噪点）
REST = 5.0  # 重读一次花了 d 秒，至少歇 REST × d 秒再读下一批：弹幕里到处是数字，不能挤掉新画面的识别
KEEP_LINES = 500
KEEP_WAITING = 200

_AGO = re.compile(r"\d+\s*(?:秒钟?|分钟?|个?小时|天|周|个?月|年|s|secs?|seconds?|m|mins?|minutes?|h|hrs?|hours?|d|days?)\s*(?:之?前|ago)", re.I)
_LONG_NUMBER = re.compile(r"(?<![\d.,])\d(?:[ -]?\d){5,}(?![\d.,]\d)")


def has_digits(text: str) -> bool:
    return any(ch.isdigit() for ch in text)


def _plain(text: str) -> str:
    """去掉空白，全角标点换成半角：OCR 两次读的常不一样。"""
    return "".join(unicodedata.normalize("NFKC", text).split())


def _shape(text: str) -> str:
    """数字（和遮掉的地方）都换成 #：两行的 shape 一样，就是只有数字变了。"""
    return re.sub(r"[\d.,:]*\d[\d.,:]*", "#", _plain(text).replace(HIDDEN, "0"))


def _no_clock(text: str) -> str:
    return _plain(_AGO.sub(" ", _TIME.sub(" ", text)))


def _code_like(text: str, old: str) -> bool:
    """有没有像验证码的数字：6 位以上，而且前一半和原来的不一样。"""
    def numbers(s):
        return [re.sub(r"\D", "", m.group()) for m in _LONG_NUMBER.finditer(_DATE.sub(" ", s))]

    before = numbers(old)
    return any(not any(len(n) == len(o) and n[:len(n) // 2] == o[:len(o) // 2] for o in before) for n in numbers(text))


def around(boxes: list, window) -> tuple:
    """重读这几处时读多大：窗口那么宽，上下多带几行。"""
    h = max(b[3] - b[1] for b in boxes)
    return (window[0], max(window[1], int(min(b[1] for b in boxes) - ABOVE * h)),
            window[2], min(window[3], int(max(b[3] for b in boxes) + BELOW * h)))


@dataclass
class _Line:
    text: str
    box: tuple
    updated: float = -1e9  # 上次因为数字变了而报它的时刻


@dataclass
class _Place:
    box: tuple
    since: float  # 最近一次变化截到的 Unix 时间
    pixels: np.ndarray | None = None  # 停住了没有，直接比像素：变化检测会漏掉 8→9 这种很小的变化
    still: float = 0.0  # 从什么时刻起没再变


class Updates:
    """一行字里只有数字变了。坐标都是虚拟桌面坐标 (左, 上, 右, 下)，时刻是 time.monotonic()。"""

    def __init__(self):
        self._lines: list[_Line] = []  # 报过的、带数字的行（遮掉的也算）
        self._waiting: list[_Place] = []
        self._lock = threading.Lock()

    def remember(self, text: str, box) -> None:
        """这个地方现在是这行字。"""
        with self._lock:
            self._put(text, box, None)

    def _put(self, text: str, box, updated: float | None) -> None:
        old = [n for n in self._lines if same_row(n.box, box)]
        self._lines = [n for n in self._lines if not any(n is o for o in old)][-KEEP_LINES:]
        if has_digits(text) or HIDDEN in text:
            last = max((n.updated for n in old), default=-1e9) if updated is None else updated
            self._lines.append(_Line(text, box, last))

    def hold(self, text: str, box, cut: bool, words: bool, small: bool, since: float) -> bool:
        """这行读到的字要不要先留着。cut：被区域的边切断了；small：变化的地方只有一两行高（更高的多半是列表在滚动）。"""
        if not has_digits(text):
            return False
        with self._lock:
            old = [n for n in self._lines if same_row(n.box, box)]
            if not (cut or any(not words or small and _shape(n.text) == _shape(text) for n in old)):
                return False
            self._wait(box, since)
            return True

    def hold_place(self, area, since: float) -> None:
        """变化的地方没读到数字：那里原来是带数字的一行，就也等它停住了重读。"""
        with self._lock:
            if any(same_row(n.box, area) for n in self._lines):
                self._wait(area, since)

    def _wait(self, box, since: float) -> None:
        self._waiting = [p for p in self._waiting if not same_row(p.box, box)][-KEEP_WAITING:] + [_Place(box, since)]

    def due(self, now: float, grab, window, take: bool = True) -> list:
        """取出停住了的（take=False：只看停没停，先不取）：同一个窗口里挨得近的一起。grab(框) = 那里现在的像素；window(框) = 它在哪个窗口。"""
        with self._lock:
            ready = []
            for p in self._waiting:
                pixels = grab(p.box)
                if p.pixels is None or p.pixels.shape != pixels.shape or (pixels.size and cv2.absdiff(p.pixels, pixels).max() > MOVED):
                    p.pixels, p.still = pixels.copy(), now
                elif now - p.still >= QUIET_S and all(now - n.updated >= EVERY_S for n in self._lines if same_row(n.box, p.box)):
                    ready.append(p)
            if not take:
                return []
            if ready:
                first = ready[0]
                ready = [p for p in ready if p is first or abs(p.box[1] - first.box[1]) <= TOGETHER and window(p.box) == window(first.box)]
                self._waiting = [p for p in self._waiting if not any(p is q for q in ready)]
            return ready

    def changed(self, text: str, box, words: bool, now: float) -> bool:
        """重读到的完整一行要不要报。"""
        with self._lock:
            old = next((n.text for n in self._lines if same_row(n.box, box)), "")
            same = _plain(old) == _plain(text)
            report = (has_digits(text) and has_digits(_no_clock(text)) and _no_clock(old) != _no_clock(text)
                      and not (masking() and words and _code_like(text, old)))
            if words and not same:
                self._put(text, box, now if report else None)
            return report
