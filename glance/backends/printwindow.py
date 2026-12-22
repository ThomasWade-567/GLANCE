"""printwindow：白名单模式下用 Windows 的 PrintWindow 一个个截窗口（v0.1/v0.2 的方式）。

有的游戏、视频播放器用这种方式截出来是全黑的，这时用 wgc。
"""

from . import WindowGrabber


class PrintWindowGrabber(WindowGrabber):
    name = "printwindow"

    def grab(self, win):
        from ..windows import grab_window

        return grab_window(win)
