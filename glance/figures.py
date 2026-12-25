"""没有文字的一行里，哪些数字值得报：计算结果、价格、百分比、日期。

以前少于 2 个字母或汉字的行一律不报，计算器的结果、价格就看不到。现在按写法挑：
- 报：带千位逗号、小数点、货币符号、百分号、「元」的数，和日期（53,376、¥128、15%、2026/12/23）。
- 不报：钟表和播放进度（12:34）。
- 没有任何标记的一串数字（1250）：只有计算器里的才报。别处的可能是验证码、CVV，旁边没有说明时 mask.py 认不出来；
  实测看整个窗口的字也分不清：身份验证器里常常只有账号名和数字。而且单独的数字多半是图标、弹幕读错的。
一直在跳的数字（帧率、倒计时、下载百分比）也不报：同一个地方的数字停住 HOLD_S 秒才报，只报最后那个。
"""

import re
import threading

HOLD_S = 1.0
MIN_SCORE = 0.8  # 小图标常被读成数字，把握不高的不要
CALCULATORS = {"calculatorapp.exe", "calc.exe"}  # 这些程序里的数字都是计算结果
SPARE_DIGITS = 2  # 去掉认得的写法后，最多还能剩几个数字

_NUMBER = r"\d{1,3}(?:[,，]\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_DATE = re.compile(r"(?:19|20)\d\d([-/.])\d{1,2}\1\d{1,2}(?!\d)")
_TIME = re.compile(r"(?<!\d)\d{1,2}[:：]\d{2}(?:[:：]\d{2})?(?!\d)")
_MARKED = re.compile(rf"[¥￥$€£]\s*(?:{_NUMBER})|(?:{_NUMBER})\s*[%％元]"
                     r"|(?<![\d,，.])\d{1,3}(?:[,，]\d{3})+(?:\.\d+)?(?![\d,，])|(?<![\d.])\d+\.\d+(?![\d.])")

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
    return bool(dates or marked) and sum(ch.isdigit() for ch in rest) <= SPARE_DIGITS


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
