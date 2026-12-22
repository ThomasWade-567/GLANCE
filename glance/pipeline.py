"""管线：截屏、分析、识别分别在自己的线程里跑，互不等待。

    截屏线程 ──► 最新帧槽 ──► 分析线程 ──► 识别队列 ──► 识别线程 ──► 事件
   （截完立刻涂黑） （只留 1 帧） （变化检测）   （有上限）     （OCR）

- 截屏线程只管截图。屏蔽的窗口在帧放进帧槽之前就涂黑了，下游谁都看不到。
  截屏快慢自适应：画面在变时最高 60 帧，静止 1 秒后慢慢降回每秒 2 帧（见 RateControl）。
- 最新帧槽只放最新的一帧：分析线程来不及看，旧帧就被新帧盖掉（计数），截屏从不等。
- 分析线程做变化检测，把停稳的区域（拷贝一份）放进识别队列。
- 识别队列有上限，满了丢最旧的区域（计数）。识别线程做 OCR、发 text 事件。
- 窗口列表不再每帧都查：每 200 毫秒刷新一次，前台窗口换了也立刻刷新。
  但有屏蔽的软件时，每帧都重新查一下各窗口的位置（很快），拖动窗口时屏蔽的内容也不会露出来。
  屏蔽的窗口只涂露出来的部分：被不透明窗口挡住的地方屏幕上本来就看不到。
  Alt+Tab、任务视图、任务栏缩略图会显示被屏蔽窗口的标题和缩略图，黑名单不为空时每帧都把它们涂黑。

和 Windows 打交道的函数（列窗口、截单个窗口等）都是从外面传进来的，
所以测试里可以换成假的，在没有屏幕的 Linux 上也能跑。
"""

import collections
import dataclasses
import hashlib
import os
import re
import threading
import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from . import selection, uia as uia_mod
from .change import ChangeTracker
from .scroll import ScrollFilter
from .confirm import NEED as CONFIRM_NEED, Confirmer
from .events import FocusEvent, FrameChangeEvent, IconEvent, RuleEvent, StatsEvent, TextEvent, UiaEvent, WindowEvent, region_of
from .layout import merge_lines
from .i18n import tr

# 自己打印的行长这样：[12:34:56] 文字。如果 Glance 的窗口也在屏幕上，
# 会把自己的输出又识别一遍，这里把它们过滤掉，避免越刷越多。
OWN_OUTPUT = re.compile(r"^\[?\d{1,2}[:：]\d{2}[:：]\d{2}\]?")

MIN_CHARS = 2  # 少于 2 个字母/汉字的碎片（如「00」「:47」）不报告
MIN_REGION = 16  # 宽或高小于这么多像素的区域（比如鼠标光标闪动）不做 OCR
WINDOW_REFRESH = 0.2  # 窗口列表每隔这么多秒刷新一次
TITLE_SETTLE = 1.0  # 同一个窗口的标题变了，新标题要保持这么多秒才报（有的程序标题一直在变）
FOCUS_WAIT = 1.0  # 新的前台窗口最多等这么多秒出现在窗口列表里（之后不再找，也不发 focus）
OCR_QUEUE_SIZE = 64  # 识别队列最多放这么多区域，满了丢最旧的
OCR_CACHE_SIZE = 64  # 记住最近这么多个区域的识别结果：一模一样的区域再出现时不重新识别
POLL = 0.1  # 线程等新数据时，最多等这么多秒就看一眼是否该退出
SETTLE_POLL = 0.02  # 有区域等着停稳时，没有新帧也每隔这么多秒检查一次
IDLE_FPS = 2.0  # 画面不动时每秒截几帧（和 v0.2 一样）
MAX_FPS = 60.0  # 画面在动时最多每秒截几帧（--max-fps）
HOLD = 1.0  # 最后一次变化后，保持最高帧率这么多秒
HALF_LIFE = 0.5  # 之后帧率每过这么多秒减半，直到降回 IDLE_FPS


def _fingerprint(pixels: np.ndarray) -> bytes:
    """区域像素的指纹（大小 + 全部像素的哈希）。只有一模一样的像素才会得到同样的指纹。"""
    h = hashlib.blake2b(digest_size=16)
    h.update(repr(pixels.shape).encode())
    h.update(np.ascontiguousarray(pixels).data)
    return h.digest()


def find_screen(screens, x: int, y: int):
    """真实屏幕坐标 (x,y) 在哪块屏幕上，返回 (编号, 屏幕)。"""
    for i, s in screens:
        if s["left"] <= x < s["left"] + s["width"] and s["top"] <= y < s["top"] + s["height"]:
            return i, s
    return screens[0]


class RateControl:
    """自适应帧率：画面在变就快截，不变就慢慢降下来。

    fixed 给出时（--interval）帧率固定，不自适应。
    """

    def __init__(self, idle_fps: float = IDLE_FPS, max_fps: float = MAX_FPS, fixed: float | None = None):
        self.idle_fps = min(idle_fps, max_fps)
        self.max_fps = max_fps
        self.fixed = fixed
        self._last_change = -1e9

    def note_change(self, now: float) -> None:
        """变化检测发现画面变了。"""
        self._last_change = now

    def fps(self, now: float) -> float:
        if self.fixed is not None:
            return 1.0 / self.fixed if self.fixed > 0 else float("inf")
        since = now - self._last_change
        if since < HOLD:
            return self.max_fps
        return max(self.max_fps * 0.5 ** ((since - HOLD) / HALF_LIFE), self.idle_fps)

    def interval(self, now: float) -> float:
        """现在两次截屏之间该隔多少秒。"""
        return 1.0 / self.fps(now)

    def poll_interval(self) -> float:
        """能告诉我们「画面没变」的后端（dxgi）：问一次几乎不花时间，就一直按最高帧率问。"""
        if self.fixed is not None:
            return self.fixed
        return 1.0 / self.max_fps


class LatestSlot:
    """只放一样东西的「槽」：新的直接盖掉旧的，放的人从不等。"""

    def __init__(self):
        self._item = None
        self._cond = threading.Condition()
        self.dropped = 0  # 还没被取走就被盖掉的次数

    def put(self, item) -> None:
        with self._cond:
            if self._item is not None:
                self.dropped += 1
            self._item = item
            self._cond.notify()

    def take(self, timeout: float) -> Any:
        """取走槽里的东西；等 timeout 秒还没有就返回 None。"""
        with self._cond:
            if self._item is None:
                self._cond.wait(timeout)
            item, self._item = self._item, None
            return item


class DropOldestQueue:
    """有上限的队列：满了就丢最旧的一个（计数），放的人从不等。"""

    def __init__(self, maxlen: int):
        self._items: collections.deque = collections.deque()
        self._maxlen = maxlen
        self._cond = threading.Condition()
        self.dropped = 0

    def put(self, item) -> None:
        with self._cond:
            if len(self._items) >= self._maxlen:
                self._items.popleft()
                self.dropped += 1
            self._items.append(item)
            self._cond.notify()

    def get(self, timeout: float) -> Any:
        with self._cond:
            if not self._items:
                self._cond.wait(timeout)
            return self._items.popleft() if self._items else None

    def __len__(self) -> int:
        with self._cond:
            return len(self._items)


class Timer:
    """记录某个环节的总耗时和次数，算平均值。可以被多个线程同时用。"""

    def __init__(self):
        self._lock = threading.Lock()
        self.count = 0
        self.total = 0.0  # 秒

    def add(self, seconds: float) -> None:
        with self._lock:
            self.count += 1
            self.total += seconds

    def snapshot(self) -> tuple[int, float]:
        with self._lock:
            return self.count, self.total


@dataclass
class Captured:
    """截屏线程放进帧槽的东西。pixels 已经涂黑过。"""

    frame: int  # 帧编号
    pixels: np.ndarray
    ts: float  # time.monotonic()
    windows: list  # 截这一帧时的窗口列表
    keeps: Callable[[str], bool] | None  # 白名单模式：哪些软件能看（算文字属于哪个程序用）
    dirty: list | None = None  # 后端说哪些地方可能变了；None = 不知道
    wall: float = 0.0  # 截到这一帧的 Unix 时间（秒）。由这一帧产生的事件，ts 都用它


@dataclass
class Region:
    """分析线程放进识别队列的一块区域。pixels 是拷贝，和帧本身无关。"""

    frame: int
    pixels: np.ndarray
    left: int  # 区域左上角在截图里的位置
    top: int
    windows: list
    keeps: Callable[[str], bool] | None
    wall: float = 0.0  # 这块区域所在那一帧截到的 Unix 时间（秒）


def wall_time(mono: float) -> float:
    """把 time.monotonic() 的时刻换成 Unix 时间（秒）。"""
    return time.time() - (time.monotonic() - mono)


@dataclass
class WinApi:
    """管线用到的 Windows 函数。默认用 glance.windows 里真的；测试里换成假的。"""

    list_windows: Callable[[], list]
    foreground_hwnd: Callable[[], int]
    app_at: Callable[..., str]
    window_rect: Callable[[int], Any]  # 只查一个窗口现在的位置
    overlay_rects: Callable[[], list] = list  # Alt+Tab、任务视图、任务栏缩略图的范围
    client_rect: Callable[[int], Any] | None = None  # 窗口内容区（不含标题栏）的位置；None = 用 window_rect
    window_gone: Callable[[int], bool] | None = None  # 窗口关掉了没有；None = 看它还在不在窗口列表里

    @classmethod
    def real(cls) -> "WinApi":
        from . import windows

        return cls(windows.list_windows, windows.foreground_hwnd, windows.app_at, windows.window_rect,
                   windows.overlay_rects, windows.client_rect, windows.window_gone)


class Pipeline:
    """把截屏、分析、识别三个线程组装起来。

    sel:         窗口选择（白名单/黑名单）
    sources:     依次尝试的截屏方式（见 glance/backends）：黑名单模式是 Backend，
                 白名单模式是 WindowGrabber。截屏线程用第一个能启动的。
    monitor:     这次截的范围 {"left", "top", "width", "height"}
    screens:     包含的每块屏幕 [(编号, 位置和大小), ...]
    make_ocr:    创建 OCR 对象的函数，每个识别线程一个
    emit:        发事件的函数（通常是 events.Emitter，它负责统一编 seq）
    rate:        帧率控制（默认自适应，空闲 2 帧、最高 60 帧）
    ocr_workers: 识别线程个数，默认 1
    icons:       图标识别（icons.IconMatcher）；None = 不找图标，也不开图标线程
    rules:       规则识别（rules.RuleEngine）；None = 不看规则包，也不开规则线程
    full_ocr:    False = 不对变化区域做 OCR（配置 "ocr": "rules" / "off"），也不开识别线程
    frame_changes: True = 每个停稳的变化区域发一个 frame_change 事件（有插件订阅时才开）
    uia:         UIA 读取（uia.Reader）；None = 不读（默认），也不开 UIA 线程
    ocr_confirm: 一行字连续几轮识别都看到才发 text 事件（见 confirm.py），默认 2；1 = 读到就发
    overlay_grabbers: 黑名单模式下，屏蔽软件的透明浮层盖住前台窗口时，用来截前台窗口自己的 WindowGrabber，
                 依次尝试；没有就照常把浮层的范围涂黑
    """

    def __init__(self, sel: selection.Selection, sources: list, monitor: dict, screens: list,
                 make_ocr: Callable[[], Any], emit: Callable, *, rate: RateControl | None = None,
                 focus_title: bool = True, ocr_workers: int = 1, win: WinApi | None = None,
                 tracker: ChangeTracker | None = None, icons=None, frame_changes: bool = False, rules=None,
                 full_ocr: bool = True, uia=None, ocr_confirm: int = CONFIRM_NEED, overlay_grabbers: list | None = None):
        if not sources:
            raise RuntimeError(tr("没有可用的截屏方式", "No capture method available"))
        self.sel = sel
        self.sources = sources
        self.source = sources[0]  # 实际在用的截屏方式，启动后确定
        self.overlay_grabbers = list(overlay_grabbers or [])
        self._grabber = None  # 正在用的那个；没有浮层时是 None
        self.failed: list[str] = []  # 启动失败的截屏方式和原因
        self.monitor = monitor
        self.screens = screens
        self.emit = emit
        self.rate = rate or RateControl()
        self.focus_title = focus_title
        self.win = win or WinApi.real()
        self.tracker = tracker or ChangeTracker()
        self.slot = LatestSlot()
        self.regions = DropOldestQueue(OCR_QUEUE_SIZE)
        self.capture_time = Timer()
        self.detect_time = Timer()
        self.ocr_time = Timer()
        self.full_ocr = full_ocr
        self._ocrs = [make_ocr() for _ in range(max(1, ocr_workers))] if full_ocr else []
        # 最近识别过的区域：像素的指纹 -> 识别结果。像素一模一样（比如来回切换窗口、鼠标移开又移回）就不再识别
        self._ocr_cache: collections.OrderedDict[bytes, list] = collections.OrderedDict()
        self._ocr_cache_lock = threading.Lock()
        self.ocr_reused = 0
        self.scrolled = ScrollFilter()  # 网页滚动时，只是换了位置的字不再报
        self.confirmer = Confirmer(ocr_confirm)  # 两次确认：只闪过一轮的字不报
        self._reused_mark = 0
        self.frame_changes = frame_changes
        self._latest: Captured | None = None  # 最新一帧（给插件的 ctx.grab 用）
        self.icons = icons
        self.icon_regions = DropOldestQueue(OCR_QUEUE_SIZE) if icons else None
        self.icon_time = Timer()
        if icons:
            from .icons import IconTracker

            self.icon_tracker = IconTracker()
        self.rules = rules
        self.rule_time = Timer()
        self._rule_mark = (0, 0.0)
        self.uia = uia
        self.uia_time = Timer()
        self.uia_limits = 0  # UIA 读的时候碰到上限的次数
        self._uia_mark = ((0, 0.0), 0)
        self._uia_boxes: list = []  # 分析线程发现的停稳的变化区域（虚拟桌面坐标），UIA 线程看前台窗口里有没有变
        self._uia_lock = threading.Lock()
        self.uia_error: BaseException | None = None  # UIA 线程出错时的错误（出错后不再读，别的照常）
        self._uia_cover: int | None = None  # replace_ocr：UIA 读得到字的窗口，整屏 OCR 跳过它
        self._frames = 0  # 截屏线程一共截了多少帧
        self._stop = threading.Event()
        self._started = threading.Event()  # 截屏方式已经启动（或者全都失败了）
        self._go = threading.Event()  # 主线程说可以开始截了
        self._error: BaseException | None = None
        self._threads = [threading.Thread(target=self._guard, args=(self._capture_loop,), name="capture", daemon=True),
                         threading.Thread(target=self._guard, args=(self._analyze_loop,), name="analyze", daemon=True)]
        self._threads += [threading.Thread(target=self._guard, args=(self._ocr_loop, ocr), name=f"ocr-{i}", daemon=True)
                          for i, ocr in enumerate(self._ocrs, 1)]
        if icons:
            self._threads.append(threading.Thread(target=self._guard, args=(self._icon_loop,), name="icons", daemon=True))
        if rules:
            self._threads.append(threading.Thread(target=self._guard, args=(self._rule_loop,), name="rules", daemon=True))
        if uia:
            self._threads.append(threading.Thread(target=self._guard, args=(self._uia_loop,), name="uia", daemon=True))
        self._stats_mark = (time.monotonic(), time.process_time(), 0, 0, 0, (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), 0)

    @property
    def backend_name(self) -> str:
        return self.source.name

    # ---- 启动、停止 ----

    def start(self, on_ready: Callable[[], None] | None = None, timeout: float = 15.0) -> None:
        """启动所有线程。等截屏方式启动好（这时 backend_name 才准），先调用 on_ready()
        （主程序在这里发 lifecycle start 事件），然后才开始截屏、发别的事件。"""
        for t in self._threads:
            t.start()
        self._started.wait(timeout)
        self.check()
        if on_ready is not None:
            on_ready()
        self._stats_mark = (time.monotonic(), time.process_time(), 0, 0, 0, (0, 0.0), (0, 0.0), (0, 0.0), (0, 0.0), 0)
        self._go.set()

    def stop(self, timeout: float = 5.0, ocr_timeout: float = 0.5) -> None:
        """让所有线程停下来。识别队列里剩下的区域不再处理。

        正在做的 OCR 可能要好几秒，不等它（最多等 ocr_timeout 秒）：识别线程是后台线程，
        程序退出时会跟着结束；它停下后也不会再发事件。
        """
        self._stop.set()
        for t in self._threads:
            if t.is_alive():
                t.join(ocr_timeout if t.name.startswith("ocr-") else timeout)

    def check(self) -> None:
        """哪个线程出错退出了，就在主线程里把错误抛出来。"""
        if self._error is not None:
            raise self._error

    def _guard(self, loop, *args) -> None:
        try:
            loop(*args)
        except BaseException as e:  # 一个线程挂了，整个管线都停，由主线程报告
            if self._error is None:
                self._error = e
            self._stop.set()
            self._started.set()

    # ---- 统计 ----

    def stats(self) -> StatsEvent:
        """从上一次调用 stats()（或 start()）到现在的统计。"""
        now, cpu_now = time.monotonic(), time.process_time()
        frames, dropped_f, dropped_r = self._frames, self.slot.dropped, self.regions.dropped
        cap, det, ocr = self.capture_time.snapshot(), self.detect_time.snapshot(), self.ocr_time.snapshot()
        icn, timeouts = self.icon_time.snapshot(), (self.icons.timeouts if self.icons else 0)
        rul, rul0 = self.rule_time.snapshot(), self._rule_mark
        self._rule_mark = rul
        reused, reused0 = self.ocr_reused, self._reused_mark
        self._reused_mark = reused
        (uia_t, uia_lim), (uia_t0, uia_lim0) = (self.uia_time.snapshot(), self.uia_limits), self._uia_mark
        self._uia_mark = (uia_t, uia_lim)
        t0, cpu0, frames0, df0, dr0, cap0, det0, ocr0, icn0, to0 = self._stats_mark
        self._stats_mark = (now, cpu_now, frames, dropped_f, dropped_r, cap, det, ocr, icn, timeouts)

        def avg_ms(cur, old):
            n = cur[0] - old[0]
            return round((cur[1] - old[1]) / n * 1000, 2) if n else 0.0

        return StatsEvent(
            fps=round((frames - frames0) / max(now - t0, 1e-9), 2),
            dropped_frames=dropped_f - df0, dropped_regions=dropped_r - dr0,
            ocr_queue=len(self.regions), capture_ms=avg_ms(cap, cap0),
            detect_ms=avg_ms(det, det0), ocr_ms=avg_ms(ocr, ocr0), backend=self.backend_name,
            # 整个 Glance 进程用的 CPU，占整台电脑的百分比（和任务管理器「进程」里的数字一样算法）
            cpu=round((cpu_now - cpu0) / max(now - t0, 1e-9) / (os.cpu_count() or 1) * 100, 1),
            icon_ms=avg_ms(icn, icn0) if self.icons else None,
            icon_timeouts=self.icons.timeouts - to0 if self.icons else None,
            rule_ms=avg_ms(rul, rul0) if self.rules else None,
            ocr_reused=reused - reused0 if self.full_ocr else None,
            uia_ms=avg_ms(uia_t, uia_t0) if self.uia else None,
            uia_limits=uia_lim - uia_lim0 if self.uia else None,
        )

    # ---- 截屏线程 ----

    def _start_source(self):
        """依次尝试 sources，用第一个能启动的。"""
        for src in self.sources:
            try:
                src.start()
            except Exception as e:
                self.failed.append(f"{src.name}{tr('：', ': ')}{e}")
                continue
            self.source = src
            return src
        raise RuntimeError(tr("所有截屏方式都启动失败：", "All capture methods failed to start: ") + tr("；", "; ").join(self.failed))

    def _capture_loop(self) -> None:
        win, sel, screens, monitor = self.win, self.sel, self.screens, self.monitor
        allow = sel.mode == selection.ALLOW
        src = self._start_source()
        self._started.set()
        try:
            while not self._go.wait(POLL):
                if self._stop.is_set():
                    return
            windows: list = []
            listed_at = -1e9
            last_focus = None  # 上一次的前台窗口编号
            last_title, new_title = None, None  # 前台窗口上次报的标题；(变成的新标题, 第一次看到它的时刻)
            last_win = None  # 上一个前台窗口（报 focus 时的样子），用来发现它被关掉了
            closed: str | None = None  # 关掉了的前台窗口，还没随 focus 报出去
            focus_wait: tuple[int, float] | None = None  # (新的前台窗口, 第一次看到它的时刻)：它还不在窗口列表里
            where_is: dict[int, int] = {}  # 白名单窗口编号 -> 它在第几块屏幕上
            frame_no = 0
            while not self._stop.is_set():
                start = time.monotonic()

                fg = win.foreground_hwnd()
                fresh = fg != last_focus or start - listed_at >= WINDOW_REFRESH
                if fresh:
                    windows = win.list_windows()
                    listed_at = start
                    if allow:
                        src.sync([w for w in windows if not w.minimized and not w.click_through and sel.keeps(w.app)])

                # 前台窗口换了：发 focus 事件。被屏蔽的软件不报标题
                if fg != last_focus:
                    w = next((w for w in windows if w.hwnd == fg), None)
                    # 上一个前台窗口关掉了（或藏起来了）：记下，跟着下一个 focus 一起报
                    if last_win is not None and (win.window_gone(last_win.hwnd) if win.window_gone
                                                 else all(x.hwnd != last_win.hwnd for x in windows)):
                        closed = last_win.app + (f" — {last_win.title}" if self.focus_title and last_win.title
                                                 and sel.keeps(last_win.app) else "")
                        last_win = None
                    # 新窗口刚弹出的一瞬间可能还不在列表里：先别记下，接着找（每帧重新列一次窗口），最多 FOCUS_WAIT 秒
                    if focus_wait is None or focus_wait[0] != fg:
                        focus_wait = (fg, start)
                    if w is not None or start - focus_wait[1] >= FOCUS_WAIT:
                        last_focus, focus_wait = fg, None
                        if w is None:  # 前台换成了找不到的窗口：之后上一个窗口再关掉就不算「关掉前台」了
                            last_win = None
                    if w is not None:
                        l, t, r, b = w.rect
                        n, _ = find_screen(screens, (l + r) // 2, (t + b) // 2)
                        title = w.title if self.focus_title and sel.keeps(w.app) else None
                        last_title, new_title, last_win = title, None, w
                        self.emit(FocusEvent(frame=frame_no + 1, app=w.app, title=title, screen=n, closed=closed))
                        closed = None
                elif fresh and self.focus_title:
                    # 没换窗口，标题变了（记事本存盘后、浏览器换页）：稳住 TITLE_SETTLE 秒再报。被屏蔽的软件不报
                    w = next((w for w in windows if w.hwnd == fg), None)
                    if w is None or not sel.keeps(w.app) or w.title == last_title:
                        new_title = None
                    elif new_title is None or new_title[0] != w.title:
                        new_title = (w.title, start)
                    elif start - new_title[1] >= TITLE_SETTLE:
                        last_title, new_title, last_win = w.title, None, w
                        l, t, r, b = w.rect
                        n, _ = find_screen(screens, (l + r) // 2, (t + b) // 2)
                        self.emit(FocusEvent(frame=frame_no + 1, app=w.app, title=w.title, screen=n, retitled=True))

                if allow:
                    # 勾选的窗口出现在、或者被拖到另一块屏幕上时，报告一下
                    for w in windows:
                        if w.listed and not w.minimized and sel.keeps(w.app):
                            l, t, r, b = w.rect
                            n, _ = find_screen(screens, (l + r) // 2, (t + b) // 2)
                            if where_is.get(w.hwnd) != n:
                                moved = w.hwnd in where_is
                                where_is[w.hwnd] = n
                                self.emit(WindowEvent(frame=frame_no + 1, app=w.app, title=w.title, screen=n, moved=moved))
                    # 白名单：只截勾选窗口自己的画面，其他地方都是黑的
                    pixels = selection.compose(windows, sel, monitor, src.grab)
                    ts, dirty, keeps, seen = time.monotonic(), None, sel.keeps, windows
                    wait = self.rate.interval(start)
                else:
                    # 黑名单：截整个屏幕，屏蔽的窗口立刻涂黑，然后才放进帧槽
                    frame = src.latest()
                    wait = self.rate.poll_interval() if src.signals_change else self.rate.interval(start)
                    if frame is None:  # 画面没变
                        self._sleep_until(start + wait)
                        continue
                    if not fresh:
                        windows = self._refresh_hidden(windows)
                    pixels, ts, dirty, keeps = frame.pixels, frame.ts, frame.dirty, None
                    seen = self._black_out(pixels, windows, fg)
                    if sel.apps:
                        # Alt+Tab 等会显示被屏蔽窗口的标题和缩略图：也涂黑。每帧都查，不等窗口列表刷新
                        selection.black_rects(pixels, win.overlay_rects(), monitor)

                frame_no += 1
                self.capture_time.add(time.monotonic() - start)
                self._frames += 1
                captured = Captured(frame_no, pixels, ts, seen, keeps, dirty, wall_time(ts))
                self._latest = captured
                self.slot.put(captured)
                self._sleep_until(start + wait)
        finally:
            src.stop()
            if self._grabber is not None:
                self._grabber.stop()

    def _black_out(self, pixels: np.ndarray, windows: list, fg: int) -> list:
        """黑名单：把屏蔽的窗口涂黑。屏蔽软件的透明浮层盖住了前台窗口时，贴上前台窗口自己的画面。

        返回这一帧画面里有的窗口：看穿了的浮层不算，免得把游戏里的东西记到聊天软件头上。
        """
        selection.black_out(pixels, windows, self.sel, self.monitor)
        target, overlays = selection.see_through_overlays(windows, self.sel, fg)
        img = self._grab_under(target)
        if img is None:  # 没有浮层，或者截不到：就用涂黑的
            return windows
        selection.paste_window(pixels, target, img, self.monitor)
        seen = [w for w in windows if not any(w is o for o in overlays)]
        selection.black_out(pixels, seen, self.sel, self.monitor)  # 别的屏蔽窗口（如置顶的小窗）重新涂黑
        return seen

    def _grab_under(self, target) -> np.ndarray | None:
        """浮层下面那个窗口自己的画面。target 是 None（没有浮层）时关掉截屏会话。"""
        if target is None:
            if self._grabber is not None:
                self._grabber.stop()
                self._grabber = None
            return None
        while self._grabber is None:
            if not self.overlay_grabbers:
                return None
            try:
                self.overlay_grabbers[0].start()
                self._grabber = self.overlay_grabbers[0]
            except Exception:
                self.overlay_grabbers.pop(0)
        self._grabber.sync([target])
        return self._grabber.grab(target)

    def _sleep_until(self, deadline: float) -> None:
        """等到 deadline（time.monotonic()）再截下一帧。

        不用 Event.wait 等：在 Windows 上它最少要等约 15.6 毫秒（系统时钟的一格），
        想 60 帧（每帧 16.7 毫秒）实际只能做到 30 帧。time.sleep 在 Python 3.11 起
        用的是高精度计时器。每次最多睡 50 毫秒，好及时发现要退出。
        """
        while not self._stop.is_set():
            left = deadline - time.monotonic()
            if left <= 0:
                return
            time.sleep(min(left, 0.05))

    def _refresh_hidden(self, windows: list) -> list:
        """窗口列表最多 200 毫秒才全部刷新一次；有屏蔽的软件时，每帧都重新查一下每个窗口的位置。

        屏蔽的窗口被拖动时不能露出来；挡在它上面的窗口被拖开时，下面露出来的部分也要马上涂黑。
        """
        if not self.sel.apps:
            return windows
        out = []
        for w in windows:
            if not w.minimized:
                rect = self.win.window_rect(w.hwnd)
                if rect is not None and rect != w.rect:
                    w = dataclasses.replace(w, rect=rect)
            out.append(w)
        return out

    # ---- 分析线程 ----

    def _analyze_loop(self) -> None:
        last: Captured | None = None  # 最近一帧：没有新帧时，停稳的区域从这里裁
        while not self._stop.is_set():
            item: Captured | None = self.slot.take(SETTLE_POLL if self.tracker.pending else POLL)
            t0 = time.monotonic()
            if item is not None:
                boxes = self.tracker.update(item.pixels, item.ts, item.dirty)
                last = item
                if self.tracker.changed:
                    self.rate.note_change(t0)
                self.detect_time.add(time.monotonic() - t0)
            elif last is not None and self.tracker.pending:
                boxes = self.tracker.poll(t0)  # 画面没变：看看等着的区域停稳了没有
            else:
                continue
            for left, top, right, bottom in boxes:
                if right - left < MIN_REGION or bottom - top < MIN_REGION:
                    continue
                crop = last.pixels[top:bottom, left:right].copy()
                region = Region(last.frame, crop, left, top, last.windows, last.keeps, last.wall)
                if self.uia:
                    ox, oy = self.monitor["left"], self.monitor["top"]
                    with self._uia_lock:
                        self._uia_boxes.append((left + ox, top + oy, right + ox, bottom + oy))
                if self.full_ocr and not self._uia_covers(last, left, top, right, bottom):
                    self.regions.put(region)
                if self.frame_changes:
                    self._emit_frame_change(last, left, top, right, bottom)
                if self.icon_regions is not None:  # 图标和 OCR 用同一批区域（各自只读，不改像素）
                    self.icon_regions.put(region)

    def _uia_covers(self, item: Captured, left: int, top: int, right: int, bottom: int) -> bool:
        """replace_ocr：区域中心所在的窗口 UIA 已经读得到字，就不用 OCR 了。"""
        cover = self._uia_cover
        if cover is None:
            return False
        from .windows import window_at

        cx = (left + right) // 2 + self.monitor["left"]
        cy = (top + bottom) // 2 + self.monitor["top"]
        w = window_at(item.windows, cx, cy, item.keeps)
        return w is not None and w.hwnd == cover

    def _emit_frame_change(self, item: Captured, left: int, top: int, right: int, bottom: int) -> None:
        x, y = left + self.monitor["left"], top + self.monitor["top"]
        w, h = right - left, bottom - top
        cx, cy = x + w // 2, y + h // 2
        n, scr = find_screen(self.screens, cx, cy)
        self.emit(FrameChangeEvent(
            frame=item.frame, ts=item.wall, bbox=[x, y, w, h], screen=n,
            region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
            app=self.win.app_at(item.windows, cx, cy, item.keeps),
        ))

    # ---- 给插件取画面（ctx.grab） ----

    def grab(self, bbox=None, screen: int | None = None, window_at=None) -> np.ndarray | None:
        """从最新一帧（已经涂黑）里裁一块，返回拷贝。坐标都是虚拟桌面坐标。

        bbox=[x, y, w, h]；screen=屏幕编号；window_at=(x, y)：这个点所在窗口的范围。
        都不写时返回整帧。范围和画面没有交集时返回 None。
        """
        item = self._latest
        if item is None:
            return None
        ox, oy = self.monitor["left"], self.monitor["top"]
        if bbox is not None:
            x, y, w, h = bbox
            rect = (x, y, x + w, y + h)
        elif window_at is not None:
            rect = None
            px, py = window_at
            for win in item.windows:  # 从上到下找第一个包含这个点的窗口
                if win.minimized or win.click_through or (item.keeps and not item.keeps(win.app)):
                    continue
                l, t, r, b = win.rect
                if l <= px < r and t <= py < b:
                    rect = win.rect
                    break
            if rect is None:  # 点不在任何窗口里：退回整块屏幕
                n, scr = find_screen(self.screens, px, py)
                rect = (scr["left"], scr["top"], scr["left"] + scr["width"], scr["top"] + scr["height"])
        elif screen is not None:
            scr = next((s for n, s in self.screens if n == screen), None)
            if scr is None:
                return None
            rect = (scr["left"], scr["top"], scr["left"] + scr["width"], scr["top"] + scr["height"])
        else:
            return item.pixels.copy()
        h, w = item.pixels.shape[:2]
        l, t = max(rect[0] - ox, 0), max(rect[1] - oy, 0)
        r, b = min(rect[2] - ox, w), min(rect[3] - oy, h)
        if r <= l or b <= t:
            return None
        return item.pixels[t:b, l:r].copy()

    # ---- 识别线程 ----

    def _ocr_loop(self, ocr) -> None:
        confirmer = self.confirmer
        while not self._stop.is_set():
            # 有等着确认的行时轮询快一点：静止的字靠下一轮对比像素来确认
            reg: Region | None = self.regions.get(min(POLL, confirmer.gap) if confirmer.pending else POLL)
            ready = [] if reg is None else self._read_region(ocr, reg)
            latest = self._latest
            ready += confirmer.check(None if latest is None else latest.pixels, time.monotonic())
            if self._stop.is_set():  # 已经在停止了：不再发事件
                return
            for event in self.scrolled.fresh(ready, time.monotonic()):
                self.emit(event)

    def _read_region(self, ocr, reg: Region) -> list:
        """识别一块区域，交给两次确认，返回这一轮确认了的 text 事件。"""
        monitor, screens = self.monitor, self.screens
        key = _fingerprint(reg.pixels)
        lines = self._cached_lines(key)
        if lines is None:
            t0 = time.monotonic()
            lines = merge_lines(ocr.read(reg.pixels))
            self.ocr_time.add(time.monotonic() - t0)
            self._remember_lines(key, lines)
        rh, rw = reg.pixels.shape[:2]
        found = []
        for item in lines:
            line = item.text
            if OWN_OUTPUT.match(line) or sum(ch.isalpha() for ch in line) < MIN_CHARS:
                continue
            # 换成真实屏幕坐标（主屏幕左上角是 (0,0)，副屏在左边/上边时可能是负数）
            x = reg.left + item.left + monitor["left"]
            y = reg.top + item.top + monitor["top"]
            w, h = item.right - item.left, item.bottom - item.top
            cx, cy = x + w // 2, y + h // 2  # 这行字的中心点
            # 九宫格位置按这行字所在的那块屏幕算
            n, scr = find_screen(screens, cx, cy)
            event = TextEvent(
                frame=reg.frame, ts=reg.wall, text=line, screen=n, bbox=[x, y, w, h],
                region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                app=self.win.app_at(reg.windows, cx, cy, reg.keeps), confidence=item.score,
            )
            # 两次确认用：这行字在截图里的位置（不加屏幕偏移）和当时的像素
            l, t = max(item.left, 0), max(item.top, 0)
            r, b = min(item.right, rw), min(item.bottom, rh)
            found.append((line, (reg.left + l, reg.top + t, reg.left + r, reg.top + b),
                          reg.pixels[t:b, l:r].copy(), event))
        rect = (reg.left, reg.top, reg.left + rw, reg.top + rh)
        return self.confirmer.read(rect, found, time.monotonic())

    def _cached_lines(self, key: bytes):
        with self._ocr_cache_lock:
            lines = self._ocr_cache.get(key)
            if lines is not None:
                self._ocr_cache.move_to_end(key)
                self.ocr_reused += 1
            return lines

    def _remember_lines(self, key: bytes, lines: list) -> None:
        with self._ocr_cache_lock:
            self._ocr_cache[key] = lines
            self._ocr_cache.move_to_end(key)
            while len(self._ocr_cache) > OCR_CACHE_SIZE:
                self._ocr_cache.popitem(last=False)

    # ---- 图标线程（启用了图标包才有） ----

    def _icon_loop(self) -> None:
        monitor, screens = self.monitor, self.screens
        ox, oy = monitor["left"], monitor["top"]
        frame, wall = 0, None
        while not self._stop.is_set():
            reg: Region | None = self.icon_regions.get(0.05 if self.icon_tracker.pending else POLL)
            now = time.monotonic()
            if reg is None:
                changes = self.icon_tracker.tick(now)
                windows, keeps, wall = [], None, None  # 「消失」是等出来的，用现在的时间
            else:
                frame, windows, keeps, wall = reg.frame, reg.windows, reg.keeps, reg.wall
                h, w = reg.pixels.shape[:2]
                l, t = reg.left + ox, reg.top + oy
                n, _ = find_screen(screens, l + w // 2, t + h // 2)
                app = self.win.app_at(windows, l + w // 2, t + h // 2, keeps)
                t0 = time.monotonic()
                found = self.icons.match(reg.pixels, n, app)
                self.icon_time.add(time.monotonic() - t0)
                for f in found:  # 换成虚拟桌面坐标
                    f.bbox = [f.bbox[0] + l, f.bbox[1] + t, f.bbox[2], f.bbox[3]]
                changes = self.icon_tracker.update((l, t, l + w, t + h), found, now)
            if self._stop.is_set():
                return
            for state, icon in changes:
                x, y, bw, bh = icon.bbox
                cx, cy = x + bw // 2, y + bh // 2
                n, scr = find_screen(screens, cx, cy)
                self.emit(IconEvent(
                    frame=frame, ts=wall if wall is not None else time.time(), name=icon.name, pack=icon.pack, state=state, bbox=list(icon.bbox), screen=n,
                    region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                    app=self.win.app_at(windows, cx, cy, keeps) if windows else "",
                    score=icon.score if state == "appear" else None,
                ))

    # ---- 规则线程（启用了规则包才有） ----

    def _rule_loop(self) -> None:
        """按规则包的 fps 看最新一帧（已涂黑）。画面没变时 ROI 也没变，用缓存的结果，几乎不花时间。"""
        monitor, screens = self.monitor, self.screens
        origin = (monitor["left"], monitor["top"])
        client_rect = self.win.client_rect or self.win.window_rect
        tick = 1 / min(self.rules.fps * 2, 60)  # 比最快的包再快一倍地醒来，各包自己按 fps 决定看不看
        while not self._stop.is_set():
            start = time.monotonic()
            item = self._latest
            if item is not None:
                changes = self.rules.step(item.pixels, origin, item.windows, self.win.foreground_hwnd(),
                                          self.sel.keeps, client_rect, start)
                self.rule_time.add(time.monotonic() - start)
                if self._stop.is_set():
                    return
                for c in changes:
                    x, y, w, h = c.reading.bbox or (0, 0, 0, 0)
                    cx, cy = x + w // 2, y + h // 2
                    n, scr = find_screen(screens, cx, cy)
                    self.emit(RuleEvent(
                        frame=item.frame, ts=wall_time(c.since), source=f"rule:{c.pack.name}.{c.rule.name}",
                        priority=c.rule.priority, pack=c.pack.name, name=c.rule.name, kind=c.rule.kind,
                        text=c.text, bbox=[x, y, w, h], screen=n,
                        region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                        app=c.app, hit=c.reading.hit, value=c.reading.value, score=c.reading.score,
                        read_text=c.reading.text,
                    ))
            self._sleep_until(start + tick)

    # ---- UIA 线程（配置 "uia" 开了才有） ----

    def _uia_loop(self) -> None:
        """前台窗口换了就读一次；之后它里面画面有变化时，最多每秒再读一次。

        只读当前选择允许观察的软件；被上面的窗口挡住的部分不读（见 uia.judge）。
        """
        try:
            self._uia_run()
        except Exception as e:  # UIA 出错不影响截屏和 OCR：只是这次不再读
            self.uia_error = e
            self._uia_cover = None
            print(tr("UIA 读取出错，这次不再读（其他照常）：{e}", "UIA reading failed and is off for this run (everything else continues): {e}",
                     e=e), flush=True)

    def _uia_run(self) -> None:
        screens, reader = self.screens, self.uia
        tracker = uia_mod.Tracker()
        with reader.thread():
            last_fg, last_read, changed = None, -1e9, False
            focus_reads = 0  # 切到窗口后的头两次读（马上一次、补读一次）还剩几次
            while not self._stop.is_set():
                self._sleep_until(time.monotonic() + POLL)
                item = self._latest
                if item is None:
                    continue
                fg = self.win.foreground_hwnd()
                w = next((w for w in item.windows if w.hwnd == fg), None)
                with self._uia_lock:
                    boxes, self._uia_boxes = self._uia_boxes, []
                if fg != last_fg:
                    self._uia_cover = None
                    if w is None:  # 窗口列表还没刷新到这个窗口：下一轮再看
                        continue
                    last_fg, changed, last_read, focus_reads = fg, True, -1e9, 2
                elif w is not None and not changed:
                    l, t, r, b = w.rect
                    changed = any(bl < r and br > l and bt < b and bb > t for bl, bt, br, bb in boxes)
                if w is None or w.minimized or not self.sel.keeps(w.app):
                    self._uia_cover = None
                    changed = False
                    continue
                now = time.monotonic()
                if not changed or now - last_read < uia_mod.REREAD_S:
                    continue
                changed, last_read = False, now
                wall = time.time()
                nodes, limited = reader.read(fg, selection.visible_parts(item.windows, fg))
                self.uia_time.add(time.monotonic() - now)
                if limited:
                    self.uia_limits += 1
                after_focus = focus_reads > 0
                if focus_reads == 2:  # 刚切到这个窗口：过一会儿再补读一次（不管画面变没变）
                    changed, last_read = True, now - uia_mod.REREAD_S + uia_mod.FOLLOW_UP_S
                focus_reads = max(focus_reads - 1, 0)
                new = tracker.diff(fg, nodes)
                if reader.s.replace_ocr:
                    # 碰到上限时没读全：剩下的部分还要靠 OCR，不能跳过。
                    # 画面变了、UIA 却没读到任何变化（Chrome 滚动时就会这样）：说明 UIA 跟不上，也交回给 OCR
                    enough = (not limited and uia_mod.text_chars(nodes) >= uia_mod.ENOUGH_CHARS
                              and (after_focus or bool(new)))
                    self._uia_cover = fg if enough else None
                if self._stop.is_set():
                    return
                for n in new:
                    l, t, r, b = n.rect
                    cx, cy = (l + r) // 2, (t + b) // 2
                    num, scr = find_screen(screens, cx, cy)
                    self.emit(UiaEvent(
                        frame=item.frame, ts=wall, app=w.app, role=n.role, name=n.name, value=n.value, state=n.state,
                        bbox=[l, t, r - l, b - t], screen=num,
                        region=region_of(cx - scr["left"], cy - scr["top"], scr["width"], scr["height"]),
                    ))
