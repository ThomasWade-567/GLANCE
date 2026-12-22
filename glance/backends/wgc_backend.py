"""wgc：白名单模式下用 Windows Graphics Capture 截选中的窗口（windows-capture 库）。

- 能截到 PrintWindow 截出来全黑的窗口（很多游戏、视频播放器）。
- 每个窗口一个截屏会话，由 windows-capture 自己的线程收帧；这里只保存每个窗口最新的一帧。
- 窗口还没收到第一帧、或者这个窗口截不了时，临时用 PrintWindow 顶上。
- Windows 11 上关掉黄色边框；Windows 10 不支持关，屏幕上会看到选中的窗口有一圈黄框。
- 只看像素：不读任何程序的内存，不注入。
"""

import sys
import threading

import numpy as np

from . import WindowGrabber


def _can_hide_border() -> bool:
    """Windows 11（版本号 22000 起）才能关掉黄色边框。"""
    return getattr(sys, "getwindowsversion", None) is not None and sys.getwindowsversion().build >= 22000


class _Session:
    """一个窗口的截屏会话。"""

    def __init__(self, hwnd: int, hide_border: bool):
        from windows_capture import WindowsCapture

        self.frame: np.ndarray | None = None  # 最新一帧（BGR）
        self.closed = False
        self._lock = threading.Lock()
        self._stopping = False
        cap = WindowsCapture(cursor_capture=False, draw_border=False if hide_border else None, window_hwnd=hwnd)

        @cap.event
        def on_frame_arrived(frame, control):
            if self._stopping:
                control.stop()
                return
            # frame_buffer 只在这个函数里有效，要拷贝出来（BGRA -> BGR）
            img = np.ascontiguousarray(frame.frame_buffer[:, :, :3])
            with self._lock:
                self.frame = img

        @cap.event
        def on_closed():
            self.closed = True

        self._control = cap.start_free_threaded()

    def latest(self) -> np.ndarray | None:
        with self._lock:
            return self.frame

    def stop(self) -> None:
        self._stopping = True
        try:
            self._control.stop()
        except Exception:
            pass


class WgcGrabber(WindowGrabber):
    name = "wgc"

    def __init__(self):
        import windows_capture  # noqa: F401  没装或不是 Windows 时这里就会出错，主程序会退回 printwindow

        self._sessions: dict[int, _Session] = {}
        self._failed: set[int] = set()  # 开不了会话的窗口，改用 PrintWindow
        self._hide_border = _can_hide_border()

    def sync(self, windows: list) -> None:
        wanted = {w.hwnd for w in windows}
        for hwnd in list(self._sessions):
            if hwnd not in wanted or self._sessions[hwnd].closed:
                self._sessions.pop(hwnd).stop()
        for hwnd in wanted - self._sessions.keys() - self._failed:
            try:
                self._sessions[hwnd] = _Session(hwnd, self._hide_border)
            except Exception:
                self._failed.add(hwnd)
        self._failed &= wanted

    def grab(self, win) -> np.ndarray | None:
        session = self._sessions.get(win.hwnd)
        img = session.latest() if session is not None else None
        if img is not None:
            img = fit(img, win.rect)
        if img is None:  # 还没收到第一帧，或者这个窗口截不了
            from ..windows import grab_window

            return grab_window(win)
        return img

    def stop(self) -> None:
        for session in self._sessions.values():
            session.stop()
        self._sessions.clear()


def fit(img: np.ndarray, rect) -> np.ndarray | None:
    """把 WGC 的画面对齐到窗口范围 rect。

    WGC 截到的画面有时比 rect 大一点：左、右、下有几像素看不见的边框（上面没有）。
    比 rect 小（窗口刚改了大小，新帧还没到）时返回 None。
    """
    l, t, r, b = rect
    w, h = r - l, b - t
    fh, fw = img.shape[:2]
    if fw < w or fh < h:
        return None
    x = (fw - w) // 2
    return img[:h, x : x + w]
