"""「AI 自动」（v0.6.5）：连上的 AI 按需要开关几个识别功能。

AI 的选择只放在看屏幕的这个进程的内存里，从不写进配置：
- 人在「高级设置」里选的不会被它改掉；AI 都断开以后（或者 Glance 重开），就回到人选的样子；
- 能开关的只有 NAMES 里的三个。屏蔽哪些软件、AI 访问、长期记忆、保存记录，这里根本碰不到。

要先下载模型的功能，AI 打不开：下载几百 MB 得由人点头（见 needs_download）。

开关不用重开进程，所以正在盯着的事（watch）和刚才的画面（look_back）都还在。
"""

import threading

NAMES = ("uia", "objects", "motion")


def allowed(config: dict) -> bool:
    """配置最外层的 "ai_auto"，没写 = 允许。"""
    return config.get("ai_auto", True) is not False


class AutoFeatures:
    def __init__(self, manual: dict[str, bool]):
        self.manual = {n: bool(manual.get(n)) for n in NAMES}  # 人选的
        self.on = dict(self.manual)  # 现在开着的
        self.turn = None  # turn(名字, 开不开) -> 成没成功；主程序都准备好以后才设上
        self.download_mb = None  # download_mb() -> 物体识别的模型还要下载多少 MB
        self._lock = threading.Lock()

    def needs_download(self, name: str) -> int:
        """AI 想开这个功能，但要先下载多少 MB；0 = 不用下载，或者人自己已经选了开。"""
        if name != "objects" or self.manual[name] or self.on[name] or self.download_mb is None:
            return 0
        return self.download_mb()

    def set(self, want: dict[str, bool]) -> list[str]:
        """开关几个功能，返回没成功的。"""
        failed = []
        with self._lock:
            for name, on in want.items():
                if on == self.on[name]:
                    continue
                if on and self.needs_download(name):
                    failed.append(name)
                    continue
                if self.turn is not None and self.turn(name, on):
                    self.on = {**self.on, name: on}
                else:
                    failed.append(name)
        return failed

    def reset(self) -> None:
        """回到人选的样子。"""
        self.set(self.manual)
