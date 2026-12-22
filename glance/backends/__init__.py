"""截屏后端：不同的截屏方式都实现同一个接口，主程序按名字挑一个用。

黑名单模式（截整个屏幕）：
- dxgi：DXGI 桌面复制（dxcam 库）。默认。画面不变时不产生新帧，几乎不花 CPU。
- mss：v0.1/v0.2 一直在用的方式。兼容性最好，兜底用。

白名单模式（只截选中的窗口）：
- wgc：Windows Graphics Capture（windows-capture 库）。默认。能截到 PrintWindow 截出来全黑的游戏、播放器。
- printwindow：v0.1/v0.2 的方式（Windows 的 PrintWindow），兜底用。
"""

from dataclasses import dataclass

import numpy as np
from ..i18n import tr

Box = tuple[int, int, int, int]  # (左, 上, 右, 下)，像素坐标

SCREEN_BACKENDS = ["dxgi", "mss"]  # 黑名单模式，按优先级排列
WINDOW_BACKENDS = ["wgc", "printwindow"]  # 白名单模式，按优先级排列
CHOICES = ["auto", *SCREEN_BACKENDS, *WINDOW_BACKENDS]


@dataclass
class Frame:
    pixels: np.ndarray  # 截到的画面，uint8，BGR，形状 (高, 宽, 3)
    ts: float  # 截到的时间，time.monotonic()
    dirty: list[Box] | None = None  # 后端能给出的变化区域；给不出为 None
    # 哪种感官（v0.4）。现在只有屏幕；以后摄像头、雷达、麦克风的后端写 camera / lidar / radar / audio
    modality: str = "screen"


class Backend:
    """截整个屏幕的后端共有的接口。

    start()、latest()、stop() 都在截屏线程里调用（有的截屏库只能在创建它的线程里用）。
    monitor 和 screens 在 __init__ 里就要准备好，主线程启动时要打印屏幕信息。
    """

    name = ""
    # True：画面没变时 latest() 返回 None，而且这样问一次几乎不花时间（dxgi）。
    # 这种后端可以一直按最高帧率去问，画面一变马上就知道。
    signals_change = False
    monitor: dict  # 这次截的范围：{"left", "top", "width", "height"}
    screens: list[tuple[int, dict]]  # 包含的每块屏幕：[(编号, 位置和大小), ...]，1 = 主屏幕

    def start(self) -> None: ...

    def latest(self) -> Frame | None:
        """最新的一帧；没有新帧返回 None。"""
        ...

    def stop(self) -> None: ...


class WindowGrabber:
    """白名单模式：一个个窗口单独截。sync() 和 grab() 都在截屏线程里调用。"""

    name = ""

    def start(self) -> None: ...

    def sync(self, windows: list) -> None:
        """现在要截的窗口有这些（已经按白名单筛过）。"""

    def grab(self, win) -> np.ndarray | None:
        """这个窗口最新的画面（BGR），大小和 win.rect 一致；没有返回 None。"""

    def stop(self) -> None: ...


def screen_chain(choice: str) -> list[str]:
    """黑名单模式下依次尝试的后端。"""
    if choice in SCREEN_BACKENDS:
        return SCREEN_BACKENDS[SCREEN_BACKENDS.index(choice):]
    return SCREEN_BACKENDS


def window_chain(choice: str) -> list[str]:
    """白名单模式下依次尝试的后端。"""
    if choice in WINDOW_BACKENDS:
        return WINDOW_BACKENDS[WINDOW_BACKENDS.index(choice):]
    return WINDOW_BACKENDS


def create_screen(name: str, monitor: int = 0) -> Backend:
    """按名字创建截整个屏幕的后端。monitor：0 = 所有屏幕，1 = 主屏幕，2 = 第二块……"""
    if name == "mss":
        from .mss_backend import MssBackend

        return MssBackend(monitor)
    if name == "dxgi":
        from .dxgi_backend import DxgiBackend

        return DxgiBackend(monitor)
    raise ValueError(tr("没有叫 {name!r} 的截屏方式", "There is no capture method called {name!r}", name=name))


def create_window(name: str) -> WindowGrabber:
    if name == "printwindow":
        from .printwindow import PrintWindowGrabber

        return PrintWindowGrabber()
    if name == "wgc":
        from .wgc_backend import WgcGrabber

        return WgcGrabber()
    raise ValueError(tr("没有叫 {name!r} 的截屏方式", "There is no capture method called {name!r}", name=name))


def make_sources(allow: bool, choice: str = "auto", monitor: int = 0) -> tuple[list, list[str]]:
    """按模式和 --backend 列出依次尝试的截屏方式。

    返回 (截屏方式列表, 提示)。创建失败的（没装、不是 Windows 等）跳过，原因放在提示里。
    """
    notes = []
    if allow:
        if choice in SCREEN_BACKENDS:
            notes.append(tr("白名单模式只截选中的窗口，不用 {c}，改为自动选择",
                            "Allow mode captures only the chosen windows and doesn't use {c}; choosing automatically", c=choice))
        names, create = window_chain(choice), lambda n: create_window(n)
    else:
        if choice in WINDOW_BACKENDS:
            notes.append(tr("{c} 只用在白名单模式，改为自动选择", "{c} is only for allow mode; choosing automatically", c=choice))
        names, create = screen_chain(choice), lambda n: create_screen(n, monitor)
    sources = []
    for name in names:
        try:
            sources.append(create(name))
        except Exception as e:
            notes.append(tr("截屏方式 {name} 用不了：{e}", "Capture method {name} is not available: {e}", name=name, e=e))
    return sources, notes
