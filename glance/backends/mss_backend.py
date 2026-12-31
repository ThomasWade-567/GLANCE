"""mss 后端：用 mss 库截屏（v0.1/v0.2 的方式）。兼容性最好，但 4K 下一帧要几十毫秒。"""

import time

import mss
import numpy as np

from . import Backend, Frame


def in_order(sct) -> list[dict]:
    """sct（mss 对象）看到的屏幕：[0] 是所有屏幕拼起来的大画面，[1] 是主屏幕，[2] 起是别的。

    mss 照 Windows 列出来的顺序给，主屏幕不一定排第一。Windows 里主屏幕的左上角总是 (0, 0)，靠这个认。
    """
    whole, *each = sct.monitors
    return [whole, *sorted(each, key=lambda m: (m["left"], m["top"]) != (0, 0))]


def monitors(monitor: int = 0) -> tuple[dict, list[tuple[int, dict]]]:
    """(这次截的范围, [(屏幕编号, 位置和大小), ...])。坐标是物理像素。

    0 = 所有屏幕拼起来的大画面，1 = 主屏幕，2 = 第二块……
    （mss 会把程序设成「感知 DPI」，所以拿到的是真实像素，不受 Windows 缩放影响。）
    """
    with mss.mss() as sct:
        found = in_order(sct)
        mon = dict(found[monitor])
        screens = [(i, dict(m)) for i, m in enumerate(found) if i > 0 and monitor in (0, i)]
    return mon, screens


class MssBackend(Backend):
    name = "mss"

    def __init__(self, monitor: int = 0):
        # 真正截屏用的对象在 start() 里创建，因为 Windows 上 mss 只能在创建它的那个线程里用
        self.monitor, self.screens = monitors(monitor)
        self._sct = None

    def start(self) -> None:
        self._sct = mss.mss()

    def latest(self) -> Frame:
        """mss 不知道画面有没有变，每次都截一张新的。"""
        shot = self._sct.grab(self.monitor)
        ts = time.monotonic()
        bgra = np.asarray(shot)
        return Frame(np.ascontiguousarray(bgra[:, :, :3]), ts)  # BGRA -> BGR

    def stop(self) -> None:
        if self._sct is not None:
            self._sct.close()
            self._sct = None
