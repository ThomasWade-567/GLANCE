"""电脑忙时自动放慢：别的程序把处理器或显卡用满了，Glance 就少截几帧、读字和认东西之间多歇一会儿。

三档：平时（不放慢）、忙（慢一半）、很忙（慢到四分之一）。看「别的程序」用掉了 Glance 用剩下的百分之几：
显卡用满时 Glance 自己占着三成，别的程序最多只有七成，直接看七成会以为不忙。Glance 放慢后自己用得少了，
比的时候仍按放慢之前自己用的算，不然会来回跳。

放慢的有：截屏的最高帧率、读字、认东西（builtin:objects）、画面标签（builtin:labels）。
不放慢的有：盯着在变的数字和进度条（慢了就看不出「掉得很快」）、视角检测（帧太少就算不准，而且默认不开）、UIA。

配置最外层的 "pace"："auto"（默认，自动）、"full"（从不放慢）；"slow"、"slowest" 是一直用某一档，测试用。
"""

from .i18n import tr

SLOWER = (1, 2, 4)  # 每一档慢几倍
BUSY = (80.0, 95.0)  # 别的程序用到 Glance 用剩下的这么多（%），该到第 1、2 档
OWN_MAX = 50.0  # Glance 自己最多按用了这么多算：别的程序几乎没在用时，不能因为 Glance 自己忙就放慢
MARGIN = 10.0  # 降到比上面低这么多，才算不忙了：免得在边上来回跳
UP = 2  # 连着这么多次都忙才放慢
DOWN = 5  # 连着这么多次都不忙才加快一档
SAMPLE_S = 2.0  # 每隔这么多秒看一次
REST_MAX = 1.0  # 读完一块字最多歇这么多秒
FIXED = {"full": 0, "slow": 1, "slowest": 2}


class Pace:
    def __init__(self, mode: str = "auto"):
        self.auto = mode == "auto"
        self.level = FIXED.get(mode, 0)
        self._up = self._down = 0
        self._own: list[float] = []  # 没放慢时 Glance 自己用了多少，和 feed 的 loads 一一对应

    @classmethod
    def from_config(cls, config: dict) -> "Pace":
        mode = config.get("pace", "auto")
        if mode != "auto" and mode not in FIXED:
            raise ValueError(tr('glance-config.json 里的 pace 只能是 "auto" 或 "full"，现在是 {v!r}',
                                'pace in glance-config.json must be "auto" or "full", not {v!r}', v=mode))
        return cls(mode)

    @property
    def slower(self) -> int:
        """现在慢几倍，1 = 没放慢。"""
        return SLOWER[self.level]

    def rest(self, seconds: float) -> float:
        """刚花了 seconds 秒读一块字，接下来歇多久。"""
        return min((self.slower - 1) * seconds, REST_MAX)

    def feed(self, loads: list[tuple[float, float]] | None) -> bool:
        """loads：处理器、显卡各一对 (别的程序, Glance 自己) 用了百分之几；None = 量不到，当作不忙。返回快慢变了没有。"""
        if not self.auto:
            return False
        before, loads = self.level, loads or []
        if before == 0 or len(self._own) != len(loads):
            self._own = [own for _, own in loads]
        others = max((o / (100 - min(max(own, was), OWN_MAX)) * 100 for (o, own), was in zip(loads, self._own)), default=0.0)
        want = sum(others >= b for b in BUSY)
        keep = sum(others >= b - MARGIN for b in BUSY)
        self._up = self._up + 1 if want > before else 0
        self._down = self._down + 1 if keep < before else 0
        if self._up >= UP:
            self.level, self._up = want, 0
        elif self._down >= DOWN:
            self.level, self._down = before - 1, 0
        return self.level != before
