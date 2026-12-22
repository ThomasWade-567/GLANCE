"""dxgi 后端：用 DXGI 桌面复制截屏（dxcam 库，OBS 等录屏软件也用这个系统接口）。

- 比 mss 快得多；画面没变时 Windows 不给新帧，这时 latest() 直接返回 None，几乎不花 CPU。
- 每块屏幕一个 dxcam 相机。多块屏幕时，把每块的画面贴到一张「大画布」上，
  坐标和 mss 的完全一样（主屏幕左上角是 (0,0)）。
- 哪块屏幕有新帧，就把那块屏幕的范围作为 dirty 交给变化检测，没变的屏幕不用比较。
- 只看像素：不读任何程序的内存，不注入。
"""

import time

import numpy as np

from . import Backend, Frame
from .mss_backend import monitors
from ..i18n import tr

FIRST_FRAME_WAIT = 2.0  # 启动时最多等这么多秒拿到每块屏幕的第一帧


def _match_outputs(dxcam, screens: list[tuple[int, dict]]) -> list[tuple[int, int, dict]]:
    """把 mss 的每块屏幕对应到 dxcam 的 (显卡编号, 输出编号)。对不上就报错（会退回 mss）。"""
    # dxcam 没有公开「每个输出在桌面上的位置」，这里读它内部记录的 DesktopCoordinates
    factory = getattr(dxcam, "__factory")
    found = {}
    for d, outputs in enumerate(factory.outputs):
        for o, out in enumerate(outputs):
            out.update_desc()
            c = out.desc.DesktopCoordinates
            found[(c.left, c.top, c.right - c.left, c.bottom - c.top)] = (d, o)
    out = []
    for _, s in screens:
        key = (s["left"], s["top"], s["width"], s["height"])
        if key not in found:
            raise RuntimeError(tr("DXGI 找不到位置为 {key} 的屏幕（可能是远程桌面或特殊的显卡设置）",
                                  "DXGI can't find the screen at {key} (maybe Remote Desktop or an unusual graphics setup)", key=key))
        out.append((*found[key], s))
    return out


class DxgiBackend(Backend):
    name = "dxgi"
    signals_change = True

    def __init__(self, monitor: int = 0):
        # 先用 mss 读屏幕信息：它会把程序设成「感知 DPI」，之后 DXGI 给的也是真实像素
        self.monitor, self.screens = monitors(monitor)
        import dxcam  # 没装或不是 Windows 时这里就会出错，主程序会退回 mss

        self._targets = _match_outputs(dxcam, self.screens)
        self._cams: list = []
        self._canvas: np.ndarray | None = None

    def start(self) -> None:
        import dxcam

        self._cams = [
            (dxcam.create(device_idx=d, output_idx=o, output_color="BGR"), s) for d, o, s in self._targets
        ]
        self._canvas = np.zeros((self.monitor["height"], self.monitor["width"], 3), dtype=np.uint8)
        # 先拿到每块屏幕的第一帧（画面不动时 Windows 可能要等一下才给）
        waiting = list(range(len(self._cams)))
        deadline = time.monotonic() + FIRST_FRAME_WAIT
        while waiting and time.monotonic() < deadline:
            waiting = [i for i in waiting if not self._paste(*self._cams[i], new_only=False)]
            if waiting:
                time.sleep(0.01)
        if waiting:
            raise RuntimeError(tr("DXGI 启动后拿不到画面", "DXGI started but returned no picture"))
        self._fresh = True

    def _paste(self, cam, screen: dict, new_only: bool = True):
        """把这块屏幕的新画面贴到画布上，返回贴的范围；没有新画面返回 None。"""
        img = cam.grab(new_frame_only=new_only)
        if img is None:
            return None
        x, y = screen["left"] - self.monitor["left"], screen["top"] - self.monitor["top"]
        h = min(img.shape[0], self._canvas.shape[0] - y)
        w = min(img.shape[1], self._canvas.shape[1] - x)
        self._canvas[y : y + h, x : x + w] = img[:h, :w]
        return (x, y, x + w, y + h)

    def latest(self) -> Frame | None:
        if self._fresh:  # start() 里已经拿到了第一帧
            self._fresh = False
            return Frame(self._canvas.copy(), time.monotonic())
        dirty = [box for cam, s in self._cams if (box := self._paste(cam, s)) is not None]
        if not dirty:
            return None
        # 交出去的是拷贝：下游会在上面涂黑，而画布要留着给下一次用
        return Frame(self._canvas.copy(), time.monotonic(), dirty)

    def stop(self) -> None:
        for cam, _ in self._cams:
            try:
                cam.release()
            except Exception:
                pass
        self._cams = []
